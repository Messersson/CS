"""决策层实验台：预测精度不等于赚钱能力。

为什么必须单独做这个实验？

`accuracy_lab.py` 已经证明：14 天价格点位的 MAPE 打不过随机漫步
（240 个配对样本，AR(1) 的 t 只有 +0.53）。但那只说明「点位猜不准」，
还不能直接推出「不能赚钱」——两者的判据不同：

  * 点位精度看 MAPE，衡量的是「预测路径离真实路径多近」；
  * 赚钱能力看扣成本后的期望收益，衡量的是「下注的赔率是否为正」。

一个 MAPE 很差但方向判断略微偏正的模型，仍可能赚钱；
反过来，一个 MAPE 很好的模型也可能每次都赢一点点、被 4.9% 成本吃光。

所以这里换一套判据，直接问四个问题：

  1. 基准率：随便买一个、持有 H 天，扣成本后赚钱的概率是多少？
  2. 信号有没有信息：信号与未来收益的秩相关（IC）是否显著不为 0？
  3. 方向判断：上涨/下跌的命中率是否显著高于 50%？
  4. 分层收益：按信号分成五档，最高档减最低档的收益差是否显著为正？

任何一条不过关，就说明「优化算法」在当前数据上没有着力点。

设计上的两个关键约束：

  * **不重叠采样**：每隔 H 天取一个观测点。若用逐日滑动窗口，
    相邻样本共享 H-1 天价格，自相关会把 t 统计量虚高好几倍。
  * **信号只用到 t 及之前的数据**：所有特征在 t 时刻即可计算，
    不引入未来信息。

用法：
    python scripts/edge_lab.py
    python scripts/edge_lab.py --horizon 30 --stride 30
"""

from __future__ import annotations

import argparse
import sys
from math import log, sqrt
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.config import DEFAULT_DATA_FILE
from cs_quant.costs import DEFAULT_COST_MODEL
from cs_quant.data import group_by_item, load_market_data


def _rank(values: list[float]) -> list[float]:
    """平均秩，用于 Spearman 相关。"""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 3:
        return 0.0
    ra, rb = _rank(a), _rank(b)
    n = len(ra)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sqrt(sum((x - ma) ** 2 for x in ra))
    db = sqrt(sum((y - mb) ** 2 for y in rb))
    if da == 0 or db == 0:
        return 0.0
    return num / (da * db)


def t_stat(values: list[float]) -> float:
    """单样本 t：均值是否显著不为 0。"""
    if len(values) < 2:
        return 0.0
    sd = pstdev(values)
    if sd == 0:
        return 0.0
    return mean(values) / (sd / sqrt(len(values)))


# ---------------------------------------------------------------------------
# 候选信号：全部只用 t 时刻及之前的数据
# ---------------------------------------------------------------------------


def sig_momentum(prices: list[float], t: int, window: int) -> float:
    """过去 window 天涨幅。经典动量。"""
    if t < window:
        return 0.0
    base = prices[t - window]
    return (prices[t] - base) / base if base else 0.0


def sig_reversal(prices: list[float], t: int, window: int) -> float:
    """短期反转：过去涨幅取负。"""
    return -sig_momentum(prices, t, window)


def sig_ma_gap(prices: list[float], t: int, window: int) -> float:
    """价格相对均线的偏离度。"""
    if t < window:
        return 0.0
    ma = mean(prices[t - window : t + 1])
    return (prices[t] - ma) / ma if ma else 0.0


def sig_vol_scaled_momentum(prices: list[float], t: int, window: int) -> float:
    """动量除以波动率。想验证「按风险调整后动量是否更有效」。"""
    if t < window + 1:
        return 0.0
    rets = [
        log(prices[i] / prices[i - 1])
        for i in range(t - window + 1, t + 1)
        if prices[i] > 0 and prices[i - 1] > 0
    ]
    if len(rets) < 2:
        return 0.0
    vol = pstdev(rets)
    if vol == 0:
        return 0.0
    return sig_momentum(prices, t, window) / vol


SIGNALS = {
    "momentum_7": lambda p, t: sig_momentum(p, t, 7),
    "momentum_30": lambda p, t: sig_momentum(p, t, 30),
    "momentum_90": lambda p, t: sig_momentum(p, t, 90),
    "reversal_7": lambda p, t: sig_reversal(p, t, 7),
    "reversal_30": lambda p, t: sig_reversal(p, t, 30),
    "ma_gap_20": lambda p, t: sig_ma_gap(p, t, 20),
    "vol_adj_mom_30": lambda p, t: sig_vol_scaled_momentum(p, t, 30),
}


# ---------------------------------------------------------------------------
# 非价格信号：供给、成交量、情绪、Steam 指数
# 这些字段与价格不同源，若含信息则不会被「价格本身是随机漫步」限制住。
# ---------------------------------------------------------------------------


def sig_supply_change(fields: dict, t: int, window: int) -> float:
    """公开供给量变化率。供给收缩（负值）理论上应推高价格。"""
    supply = fields["supply"]
    if t < window or not supply[t - window]:
        return 0.0
    return (supply[t] - supply[t - window]) / supply[t - window]


def sig_volume_expansion(fields: dict, t: int) -> float:
    """近 7 日成交量相对近 60 日均值的倍数。放量常伴随趋势启动。"""
    volume = fields["volume"]
    if t < 60:
        return 0.0
    short = mean(volume[t - 6 : t + 1])
    long = mean(volume[t - 59 : t + 1])
    return short / long if long else 0.0


def sig_sentiment(fields: dict, t: int) -> float:
    """市场情绪指标原值。"""
    return fields["sentiment"][t]


def sig_steam_index_change(fields: dict, t: int, window: int = 30) -> float:
    """Steam 大盘指数变化率：衡量整个饰品市场的系统性走势。"""
    idx = fields["steam_index"]
    if t < window or not idx[t - window]:
        return 0.0
    return (idx[t] - idx[t - window]) / idx[t - window]


FIELD_SIGNALS = {
    "supply_chg_30": lambda f, t: sig_supply_change(f, t, 30),
    "supply_chg_90": lambda f, t: sig_supply_change(f, t, 90),
    "volume_expand": lambda f, t: sig_volume_expansion(f, t),
    "sentiment": lambda f, t: sig_sentiment(f, t),
    "steam_idx_30": lambda f, t: sig_steam_index_change(f, t, 30),
}


def build_panel(data_file: Path, horizon: int, stride: int) -> tuple[list[dict], list[str]]:
    """构造横截面面板：每个采样日 × 每个标的。

    只在 stride 的整数倍处采样，保证样本间不重叠。
    """
    grouped = group_by_item(load_market_data(data_file))
    series: dict[str, list[float]] = {}
    fields: dict[str, dict[str, list[float]]] = {}
    for item_id, records in grouped.items():
        ordered = sorted(records, key=lambda r: r.date)
        series[item_id] = [r.price for r in ordered]
        fields[item_id] = {
            "supply": [r.supply for r in ordered],
            "volume": [r.volume for r in ordered],
            "sentiment": [r.sentiment for r in ordered],
            "steam_index": [r.steam_index for r in ordered],
        }

    n_days = min(len(v) for v in series.values())
    warmup = 95  # 覆盖最长回看窗口（90）
    rows: list[dict] = []

    for t in range(warmup, n_days - horizon, stride):
        for item_id, prices in series.items():
            fwd = (prices[t + horizon] - prices[t]) / prices[t] if prices[t] else None
            if fwd is None:
                continue
            row = {"date_index": t, "item_id": item_id, "fwd_return": fwd}
            for name, fn in SIGNALS.items():
                row[name] = fn(prices, t)
            for name, fn in FIELD_SIGNALS.items():
                row[name] = fn(fields[item_id], t)
            rows.append(row)

    return rows, list(series.keys())


def evaluate(rows: list[dict], signal_names: list[str], cost: float, horizon: int) -> None:
    dates = sorted({r["date_index"] for r in rows})
    print(f"\n面板规模: {len(rows)} 个观测，{len(dates)} 个不重叠采样日，"
          f"{len({r['item_id'] for r in rows})} 个标的")
    print(f"往返成本: {cost * 100:.2f}%  持有期: {horizon} 天\n")

    fwd_all = [r["fwd_return"] for r in rows]
    breakeven = cost
    beat = sum(1 for x in fwd_all if x > breakeven)
    print("=" * 78)
    print("问题 1：基准率——随便买一个持有到底，扣成本后赚钱的概率")
    print("=" * 78)
    print(f"  平均毛收益      {mean(fwd_all) * 100:+.2f}%")
    print(f"  中位毛收益      {median(fwd_all) * 100:+.2f}%")
    print(f"  平均净收益      {(mean(fwd_all) - cost) * 100:+.2f}%")
    print(f"  净收益 > 0 占比 {beat / len(fwd_all) * 100:.1f}%  ({beat}/{len(fwd_all)})")
    print(f"  毛收益标准差    {pstdev(fwd_all) * 100:.2f}%")

    print("\n" + "=" * 78)
    print("问题 2/3/4：各信号是否含有可用信息")
    print("=" * 78)
    header = f"{'信号':<18}{'IC':>9}{'IC_t':>8}{'方向命中':>10}{'命中_t':>8}{'最高档净':>11}{'多空差':>10}"
    print(header)
    print("-" * 78)

    for name in signal_names:
        # --- IC：每个采样日内做横截面秩相关，再对时间序列求均值 ---
        ics: list[float] = []
        for d in dates:
            sub = [r for r in rows if r["date_index"] == d]
            if len(sub) < 10:
                continue
            ics.append(spearman([r[name] for r in sub], [r["fwd_return"] for r in sub]))
        ic_mean = mean(ics) if ics else 0.0
        ic_t = t_stat(ics)

        # --- 方向命中：只在信号非零时下注，猜符号 ---
        hits: list[float] = []
        for r in rows:
            s = r[name]
            if s == 0:
                continue
            pred_up = s > 0
            realized_up = r["fwd_return"] > 0
            hits.append(1.0 if pred_up == realized_up else 0.0)
        hit_rate = mean(hits) if hits else 0.0
        # 二项检验的正态近似：H0 为 p=0.5
        hit_t = (
            (hit_rate - 0.5) / sqrt(0.25 / len(hits)) if len(hits) > 1 else 0.0
        )

        # --- 分层：每个采样日按信号分五档，看最高档的净收益与多空差 ---
        top_nets: list[float] = []
        spreads: list[float] = []
        for d in dates:
            sub = [r for r in rows if r["date_index"] == d]
            if len(sub) < 10:
                continue
            sub.sort(key=lambda r: r[name])
            k = max(1, len(sub) // 5)
            bottom = sub[:k]
            top = sub[-k:]
            top_nets.append(mean(r["fwd_return"] for r in top) - cost)
            spreads.append(
                mean(r["fwd_return"] for r in top) - mean(r["fwd_return"] for r in bottom)
            )
        top_net = mean(top_nets) if top_nets else 0.0
        spread = mean(spreads) if spreads else 0.0

        print(
            f"{name:<18}{ic_mean:>+9.4f}{ic_t:>+8.2f}"
            f"{hit_rate * 100:>9.1f}%{hit_t:>+8.2f}"
            f"{top_net * 100:>+10.2f}%{spread * 100:>+9.2f}%"
        )

    print("-" * 78)
    print("判据：IC_t > 2 且 多空差 > 成本 才算有可用信息；否则优化算法没有着力点。")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA_FILE))
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--stride", type=int, default=0, help="采样间隔，默认等于 horizon")
    args = parser.parse_args()

    stride = args.stride or args.horizon
    cost = DEFAULT_COST_MODEL.breakeven_move(args.horizon)
    rows, _ = build_panel(Path(args.data), args.horizon, stride)
    evaluate(rows, list(SIGNALS.keys()) + list(FIELD_SIGNALS.keys()), cost, args.horizon)


if __name__ == "__main__":
    main()
