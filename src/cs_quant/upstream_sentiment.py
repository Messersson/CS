"""基于真实 GitHub 上游仓库改进的 CS2 市场情绪模型适配器（Upstream-Grounded）。

对应上游检出与审计记录见 `docs/upstreams.md`。本模块直接承接三个已核验、无泄漏的真实上游仓库：
  1. **`DidierRLopes/fear-greed-index`**（`CNNFearAndGreedIndex` / `FearAndGreedIndicator` 结构）
     - 严格按 CNN 7 维度构造 CS2 恐慌贪婪指标与逐项状态变更审计报告：
       `Market Momentum` / `Market Volatility` / `Price Strength (NHNL)` /
       `Price Breadth (McOsc)` / `Put-Call Panic Proxy` / `Safe Haven Demand` /
       `Speculative Risk-On Demand`（全部严格因果，零未来泄漏）。
  2. **`hackingthemarkets/sentiment-fear-and-greed`**（`FearGreedStrategy` / `VIXStrategy` / `PutCallStrategy`）
     - 直接迁移其三套经典极端情绪反转阈值策略，并适配 CS2 `T+7` + 真实卖出手续费口径进行回测检验。
  3. **`AI4Finance-Foundation/FinGPT`**（`FinGPT_Sentiment_Analysis_v3/quantitative_sentiment.py` & Prompt）
     - 遵循上游核心原则：**语言情感（linguistic sentiment）与量化冲击（quantitative impact）分离保存、显式组合**；
     - 优先直接动态加载 `vendor/FinGPT/fingpt/FinGPT_Sentiment_Analysis_v3/quantitative_sentiment.py`
       的 `earnings_impact` 语义，并提供 CS2 版 `price_surprise_impact` 与 FinGPT v3 官方 Prompt。

注：`vendor/fear-greed-lstm` 经源码审计存在同日窗口目标泄漏（`DataPreprocessor.py` 用当日特征预测当日 `Close`），
已记录于 `docs/upstreams.md`，**严禁抄入生产**。
`Jaidaar9154/cs2-skins-market-hub` 经审计无源码且含可疑 `.exe` 压缩包，已立即删除未解压。
"""

from __future__ import annotations

import importlib.util
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .costs import sell_fee_only_model
from .data import MarketRecord
from .panel_ml import CAT_TO_ID, FEATURE_NAMES, item_category

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FINGPT_QUANT_PATH = (
    PROJECT_ROOT
    / "vendor"
    / "FinGPT"
    / "fingpt"
    / "FinGPT_Sentiment_Analysis_v3"
    / "quantitative_sentiment.py"
)


def _load_upstream_fingpt_quant():
    """若本地存在 `vendor/FinGPT`，直接加载上游 `quantitative_sentiment.py`。"""
    if not FINGPT_QUANT_PATH.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("upstream_fingpt_quant", str(FINGPT_QUANT_PATH))
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


def cs2_price_surprise_impact(
    actual_return: float,
    expected_return: float,
    *,
    threshold: float = 0.03,
) -> dict[str, Any]:
    """适配 FinGPT `quantitative_sentiment.earnings_impact`：分离「量化超预期冲击」与文本情感。

    说明：FinGPT 上游 `earnings_impact(actual, consensus, threshold)` 在 consensus=0 时抛错；
    CS2 收益率可能接近 0，故在水平价空间 `1 + r`（即 `actual_price = 1 + actual_return`,
    `expected_price = 1 + expected_return > 0`）上复用上游函数，语义完全对齐且零除零风险。
    """
    if threshold < 0:
        raise ValueError("threshold must not be negative")
    act = max(1e-6, 1.0 + float(actual_return))
    exp = max(1e-6, 1.0 + float(expected_return))
    mod = _load_upstream_fingpt_quant()
    if mod is not None and hasattr(mod, "earnings_impact"):
        res = mod.earnings_impact(act, exp, threshold=threshold)
        return {**res, "source": "vendor/FinGPT/quantitative_sentiment.py"}
    surprise = (act - exp) / abs(exp)
    if surprise > threshold:
        label = "positive"
    elif surprise < -threshold:
        label = "negative"
    else:
        label = "neutral"
    return {"label": label, "surprise": surprise, "source": "fallback_mirror"}


def build_fingpt_v3_sentiment_prompt(text: str) -> str:
    """复用 FinGPT v3 README 官方指令模板（`negative / neutral / positive`）。"""
    return (
        "Instruction: What is the sentiment of this CS2 market news? "
        "Please choose an answer from {negative/neutral/positive}\n"
        f"Input: {str(text or '').strip()[:600]}\n"
        "Answer: "
    )


def combine_linguistic_and_quant_sentiment(
    linguistic_label: str,
    actual_return: float,
    expected_return: float,
    *,
    threshold: float = 0.03,
) -> dict[str, Any]:
    """显式保留并合成 FinGPT 双轨信号：语言情感 vs 量化市场冲击。"""
    lbl_map = {"negative": -1.0, "bearish": -1.0, "neutral": 0.0, "positive": 1.0, "bullish": 1.0}
    ling_norm = str(linguistic_label or "neutral").strip().lower()
    ling_score = lbl_map.get(ling_norm, 0.0)
    impact = cs2_price_surprise_impact(actual_return, expected_return, threshold=threshold)
    quant_score = lbl_map.get(str(impact["label"]), 0.0)
    return {
        "linguistic_label": ling_norm,
        "linguistic_score": ling_score,
        "quantitative_impact": impact,
        "quantitative_score": quant_score,
        "agreement": ling_score * quant_score > 0,
        "combined_score": round(0.5 * ling_score + 0.5 * quant_score, 3),
    }


# ---------------------------------------------------------------------------
# 1) DidierRLopes/fear-greed-index 风格：CNN 7 维度 CS2 指标对象与因果报告
# ---------------------------------------------------------------------------

def _score_to_cnn_label(score_0_100: float) -> str:
    s = float(score_0_100)
    if s < 25.0:
        return "Extreme Fear"
    if s < 45.0:
        return "Fear"
    if s < 55.0:
        return "Neutral"
    if s < 75.0:
        return "Greed"
    return "Extreme Greed"


@dataclass
class CS2FearAndGreedIndicator:
    """对齐 `DidierRLopes/fear-greed-index` 的 `FearAndGreedIndicator` 接口。"""

    type_indicator: str
    score: float
    sentiment: str
    summary: str
    last_score: float | None = None
    last_sentiment: str = "N/A"
    update_on: str = ""

    def get_report(self) -> dict[str, Any]:
        return {
            "indicator": self.type_indicator,
            "score": round(self.score, 2),
            "sentiment": self.sentiment,
            "last_score": round(self.last_score, 2) if self.last_score is not None else None,
            "last_sentiment": self.last_sentiment,
            "delta": round(self.score - self.last_score, 2) if self.last_score is not None else None,
            "update_on": self.update_on,
            "summary": self.summary,
        }


def _causal_pct_rank(arr: np.ndarray, window: int = 90, min_history: int = 10) -> np.ndarray:
    out = np.full(len(arr), 50.0, dtype=np.float64)
    for t in range(len(arr)):
        v = arr[t]
        if not math.isfinite(v):
            continue
        hist = arr[max(0, t - window + 1) : t + 1]
        hist = hist[np.isfinite(hist)]
        if len(hist) >= min_history:
            out[t] = float(np.mean(hist <= v)) * 100.0
    return out


def compute_cnn7_cs2_fear_greed(
    panel: dict[str, Any],
    *,
    window: int = 90,
    min_history: int = 10,
) -> dict[str, Any]:
    """按 CNN / `DidierRLopes/fear-greed-index` 完整 7 维度构建严格因果 CS2 情绪指数。"""
    X = panel["X"]
    dates = panel["dates"]
    cats = panel["cats"]
    idx_r7 = FEATURE_NAMES.index("ret_7d")
    idx_dma30 = FEATURE_NAMES.index("dist_ma30")
    idx_pos30 = FEATURE_NAMES.index("pos_range_30")
    idx_vol14 = FEATURE_NAMES.index("vol_14d")

    date_rows: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(dates):
        date_rows[str(d)].append(i)
    sorted_dates = sorted(date_rows.keys())
    n = len(sorted_dates)

    mom_raw = np.zeros(n)        # 1. Market Momentum (avg dist_ma30)
    vol_raw = np.zeros(n)        # 2. Market Volatility (avg vol_14d -> CS2 VIX)
    nhnl_raw = np.zeros(n)       # 3. Price Strength (Near 30d High - Near 30d Low share)
    adv7_raw = np.zeros(n)       # 4. Breadth input (advancing ratio 7d -> McOsc)
    putcall_raw = np.zeros(n)    # 5. Put/Call proxy (crash<-8% / surge>+8%)
    safehaven_raw = np.zeros(n)  # 6. Safe Haven Demand (knife+glove - gun+case)
    riskon_raw = np.zeros(n)     # 7. Speculative Risk-On (case - knife+glove)

    c_knife = CAT_TO_ID.get("knife", -1)
    c_glove = CAT_TO_ID.get("glove", -1)
    c_case = CAT_TO_ID.get("case", -1)
    c_gun = CAT_TO_ID.get("gun", -1)

    for t, d in enumerate(sorted_dates):
        idxs = np.asarray(date_rows[d], dtype=np.int64)
        r7 = X[idxs, idx_r7]
        dm30 = X[idxs, idx_dma30]
        p30 = X[idxs, idx_pos30]
        v14 = X[idxs, idx_vol14]
        cs = cats[idxs]

        mom_raw[t] = float(np.mean(dm30))
        vol_raw[t] = float(np.mean(v14))
        nhnl_raw[t] = float(np.mean(p30 >= 0.90) - np.mean(p30 <= 0.10))
        adv7_raw[t] = float(np.mean(r7 > 0.0))
        crash = float(np.mean(r7 < -0.08))
        surge = float(np.mean(r7 > 0.08))
        putcall_raw[t] = crash / max(0.01, surge)

        blue_mask = (cs == c_knife) | (cs == c_glove)
        cyc_mask = (cs == c_case) | (cs == c_gun)
        case_mask = cs == c_case
        r_blue = float(np.mean(r7[blue_mask])) if np.any(blue_mask) else 0.0
        r_cyc = float(np.mean(r7[cyc_mask])) if np.any(cyc_mask) else 0.0
        r_case = float(np.mean(r7[case_mask])) if np.any(case_mask) else 0.0
        # 蓝筹走强跑赢普品 = 资金避险（Safe Haven）；箱子领涨跑赢刀/手套 = 高风险投机偏好（Risk-On）
        safehaven_raw[t] = r_cyc - r_blue   # 高值表示 risk-on 偏贪婪，低值表示躲进刀/手套避险
        riskon_raw[t] = r_case - r_blue

    # 类 McClellan 宽度震荡
    mc_osc = np.zeros(n)
    for t in range(n):
        mc_osc[t] = float(np.mean(adv7_raw[max(0, t - 6) : t + 1]) - np.mean(adv7_raw[max(0, t - 29) : t + 1]))

    # 7 个等权因果百分位分项（0=极恐, 100=极贪）
    p_mom = _causal_pct_rank(mom_raw, window, min_history)
    p_vol = _causal_pct_rank(-vol_raw, window, min_history)        # 波动高=恐慌
    p_nhnl = _causal_pct_rank(nhnl_raw, window, min_history)
    p_mcosc = _causal_pct_rank(mc_osc, window, min_history)
    p_pc = _causal_pct_rank(-putcall_raw, window, min_history)     # 暴跌/暴涨比高=恐慌
    p_safe = _causal_pct_rank(safehaven_raw, window, min_history)
    p_risk = _causal_pct_rank(riskon_raw, window, min_history)

    composite = (p_mom + p_vol + p_nhnl + p_mcosc + p_pc + p_safe + p_risk) / 7.0

    daily: list[dict[str, Any]] = []
    for t, d in enumerate(sorted_dates):
        daily.append({
            "date": d,
            "fear_greed_7": round(float(composite[t]), 2),
            "sentiment": _score_to_cnn_label(composite[t]),
            "vix_pct": round(float(vol_raw[t] * 100.0), 3),
            "put_call_ratio": round(float(putcall_raw[t]), 3),
            "nhnl_spread": round(float(nhnl_raw[t]), 4),
            "mc_osc": round(float(mc_osc[t]), 4),
            "components": {
                "Market Momentum": round(float(p_mom[t]), 2),
                "Market Volatility": round(float(p_vol[t]), 2),
                "Price Strength": round(float(p_nhnl[t]), 2),
                "Price Breadth": round(float(p_mcosc[t]), 2),
                "Put and Call Options": round(float(p_pc[t]), 2),
                "Safe Haven Demand": round(float(p_safe[t]), 2),
                "Risk-On Demand": round(float(p_risk[t]), 2),
            },
        })

    # 最新日 7 个 DidierRLopes 风格 FearAndGreedIndicator 报告对象
    latest_indicators: list[dict[str, Any]] = []
    if n >= 1:
        prev_t = max(0, n - 6)  # 5 个交易日前
        specs = [
            ("Market Momentum", p_mom, f"全盘相对 MA30 平均偏离 {mom_raw[-1]*100:+.2f}%"),
            ("Market Volatility", p_vol, f"CS2-VIX（14日均波动）{vol_raw[-1]*100:.2f}%"),
            ("Price Strength", p_nhnl, f"30日新高减新低占比 {nhnl_raw[-1]*100:+.1f}%"),
            ("Price Breadth", p_mcosc, f"类 McClellan 宽度震荡 {mc_osc[-1]:+.4f}"),
            ("Put and Call Options", p_pc, f"恐慌/狂热比（7d跌>8% / 涨>8%）{putcall_raw[-1]:.2f}"),
            ("Safe Haven Demand", p_safe, f"枪皮+箱子减刀/手套 7d 强弱差 {safehaven_raw[-1]*100:+.2f}%"),
            ("Risk-On Demand", p_risk, f"箱子减刀/手套 7d 投机偏好 {riskon_raw[-1]*100:+.2f}%"),
        ]
        for name, series, summary in specs:
            ind = CS2FearAndGreedIndicator(
                type_indicator=name,
                score=float(series[-1]),
                sentiment=_score_to_cnn_label(series[-1]),
                summary=summary,
                last_score=float(series[prev_t]) if n > 1 else None,
                last_sentiment=_score_to_cnn_label(series[prev_t]) if n > 1 else "N/A",
                update_on=sorted_dates[-1],
            )
            latest_indicators.append(ind.get_report())

    return {
        "upstream": "DidierRLopes/fear-greed-index (CNN 7-indicator architecture)",
        "dates": sorted_dates,
        "daily": daily,
        "latest": daily[-1] if daily else None,
        "latest_indicators_report": latest_indicators,
    }


# ---------------------------------------------------------------------------
# 2) hackingthemarkets/sentiment-fear-and-greed 三套真实反向策略 CS2 迁移与回测
# ---------------------------------------------------------------------------

def backtest_hackingthemarkets_strategies(
    cnn7_daily: list[dict[str, Any]],
    grouped: dict[str, list[MarketRecord]],
    *,
    platform: str = "youpin",
    min_hold_days: int = 7,
    slippage_bps: float = 20.0,
    fg_buy: float = 20.0,
    fg_sell: float = 85.0,
    vix_buy_pct: float = 3.5,
    vix_sell_pct: float = 1.5,
    pc_buy: float = 1.5,
    pc_sell: float = 0.25,
) -> dict[str, Any]:
    """直接迁移 `hackingthemarkets/sentiment-fear-and-greed` 三策略至 CS2 等权市场篮子。

    严格因果：信号使用 `t-1` 收盘指标，成交使用 `t` 日开盘价，遵守 T+7 锁定与真实卖出手续费。
    """
    fee_rate = float(sell_fee_only_model(platform).fee_rate)
    slip = slippage_bps / 10_000.0

    # 构建等权全市场日收益索引（开盘与收盘均价）
    daily_close: dict[str, list[float]] = defaultdict(list)
    daily_open: dict[str, list[float]] = defaultdict(list)
    for recs in grouped.values():
        for r in recs:
            ds = r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date)
            daily_close[ds].append(float(r.price))
            daily_open[ds].append(float(r.open if (r.open is not None and r.open > 0) else r.price))

    mkt_dates = sorted(set(x["date"] for x in cnn7_daily) & set(daily_close.keys()))
    if len(mkt_dates) < 10:
        return {"error": "insufficient_dates"}
    # 构建严格连续等权篮子价格指数
    close_map: dict[str, float] = {}
    open_map: dict[str, float] = {}
    for d in mkt_dates:
        close_map[d] = float(np.mean(daily_close[d]))
        open_map[d] = float(np.mean(daily_open[d]))
    by_date = {x["date"]: x for x in cnn7_daily}

    def _run_rule(name: str, buy_fn, sell_fn) -> dict[str, Any]:
        cash = 1.0
        units = 0.0
        entry_i = -1
        trades = 0
        wins = 0
        entry_cost = 0.0
        eq_curve: list[float] = []

        for i, d in enumerate(mkt_dates):
            if i > 0:
                prev = by_date[mkt_dates[i - 1]]
                op = open_map[d]
                if units == 0.0 and buy_fn(prev):
                    fill = op * (1.0 + slip)
                    units = cash / fill
                    entry_cost = cash
                    cash = 0.0
                    entry_i = i
                    trades += 1
                elif units > 0.0 and (i - entry_i) >= min_hold_days and sell_fn(prev):
                    fill = op * (1.0 - slip)
                    proceeds = units * fill * (1.0 - fee_rate)
                    if proceeds > entry_cost:
                        wins += 1
                    cash = proceeds
                    units = 0.0
            eq_curve.append(cash + units * close_map[d])

        # 期末按扣费净值结算
        final_eq = cash + (units * close_map[mkt_dates[-1]] * (1.0 - slip) * (1.0 - fee_rate) if units > 0 else 0.0)
        arr = np.asarray(eq_curve, dtype=np.float64)
        peaks = np.maximum.accumulate(arr)
        max_dd = float(np.min((arr - peaks) / np.maximum(1e-9, peaks)))
        return {
            "strategy": name,
            "net_return": round(final_eq - 1.0, 4),
            "max_drawdown": round(max_dd, 4),
            "entries": trades,
            "closed_wins": wins,
            "time_in_market": round(float(np.mean([1.0 if i else 0.0 for i in [e != eq_curve[0] for e in eq_curve]])), 3),
        }

    # 等权持有基准（扣单边卖出费与双边滑点）
    bh_ret = (close_map[mkt_dates[-1]] * (1.0 - slip) * (1.0 - fee_rate)) / (open_map[mkt_dates[0]] * (1.0 + slip)) - 1.0

    return {
        "upstream": "hackingthemarkets/sentiment-fear-and-greed",
        "window": f"{mkt_dates[0]}..{mkt_dates[-1]}",
        "n_days": len(mkt_dates),
        "platform": platform,
        "buy_and_hold_net_return": round(bh_ret, 4),
        "strategies": [
            _run_rule(
                f"FearGreedStrategy(<{fg_buy}/>{fg_sell})",
                lambda r: r["fear_greed_7"] < fg_buy,
                lambda r: r["fear_greed_7"] > fg_sell,
            ),
            _run_rule(
                f"VIXStrategy(>{vix_buy_pct}%/<{vix_sell_pct}%)",
                lambda r: r["vix_pct"] > vix_buy_pct,
                lambda r: r["vix_pct"] < vix_sell_pct,
            ),
            _run_rule(
                f"PutCallStrategy(>{pc_buy}/<{pc_sell})",
                lambda r: r["put_call_ratio"] > pc_buy,
                lambda r: r["put_call_ratio"] < pc_sell,
            ),
        ],
    }
