"""特征工程探索：找出真正能区分五种阶段的可观测特征。

为什么需要这一步？
`market_maker.py` 现有规则的阈值是拍脑袋写的，实测发现在真实派发期
`volume_ratio_7d_30d` 的中位数只有 1.05，而规则要求 > 1.35——
这个条件在派发期 0% 成立，导致召回率为 0。

这里把候选特征在五个阶段上的分布摊开，看哪些真的有区分度。
注意：volume_ratio 是「7日均量 / 30日均量」，是个比值，天然贴着 1.0，
不能当「放量倍数」用。真正衡量放量的应该是「当期量 / 长期中位数」。
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import group_by_item, load_market_data

WARMUP = 60
PHASES = ["quiet", "absorb", "markup", "distribute", "markdown"]
CN = {"quiet": "震荡观望", "absorb": "吸筹布局", "markup": "拉升进攻",
      "distribute": "派发出货", "markdown": "砸盘下行"}


def load_truth(path):
    truth = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


def pct(values, days):
    if len(values) <= days or values[-days - 1] == 0:
        return 0.0
    return (values[-1] - values[-days - 1]) / values[-days - 1]


def features(records, index):
    window = records[: index + 1]
    prices = [r.price for r in window]
    volumes = [r.volume for r in window]
    supplies = [r.supply for r in window]
    if len(prices) < 60:
        return None
    c7, c14, c30 = pct(prices, 7), pct(prices, 14), pct(prices, 30)
    # 放量的正确度量：近 7 日均量 / 近 60 日均量的中位数
    long_median = median(volumes[-60:])
    vol_expansion = mean(volumes[-7:]) / long_median if long_median > 0 else 1.0
    vol_ratio = mean(volumes[-7:]) / mean(volumes[-30:]) if mean(volumes[-30:]) else 1.0
    # 供给：近 14 日变化 vs 前 30 日趋势
    sup14 = pct(supplies, 14)
    sup30 = pct(supplies, 30)
    # 动量衰减：短期动量 / 中期动量。派发期的典型特征是「中期涨得多、近期滞涨」
    decel = c7 / c30 if abs(c30) > 1e-6 else 0.0
    # 波动率
    rets = [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(-30, 0) if prices[i - 1]]
    vol30 = pstdev(rets) if len(rets) > 3 else 0.0
    return {
        "c7": c7, "c14": c14, "c30": c30,
        "vol_expansion": vol_expansion, "vol_ratio": vol_ratio,
        "sup14": sup14, "sup30": sup30,
        "sup_diff": sup14 - sup30,
        "decel": decel, "vol30": vol30,
    }


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sim_main_force.csv"
    truth_path = path.with_name(path.stem + "_truth.csv")
    grouped = group_by_item(load_market_data(path))
    truth = load_truth(truth_path)

    buckets = defaultdict(lambda: defaultdict(list))
    for item_id in sorted(grouped)[:10]:
        records = grouped[item_id]
        for index in range(WARMUP, len(records)):
            phase = truth.get((item_id, records[index].date.isoformat()))
            if not phase:
                continue
            row = features(records, index)
            if not row:
                continue
            for key, value in row.items():
                buckets[phase][key].append(value)

    keys = ["c7", "c14", "c30", "vol_expansion", "vol_ratio", "sup14", "sup30", "sup_diff", "decel", "vol30"]
    print(f"{'feature':<15s}" + "".join(f"{CN[p]:>12s}" for p in PHASES))
    print("-" * 78)

    def med(phase, key):
        seq = buckets[phase][key]
        return median(seq) if seq else float("nan")

    for key in keys:
        cells = "".join(f"{med(p, key):>12.4f}" for p in PHASES)
        print(f"{key:<15s}{cells}")

    # 区分度：用「各阶段中位数的极差 / 全局标准差」衡量一个特征有多能分开阶段
    print("\n区分度（阶段中位数极差 / 全局标准差，越大越能区分）:")
    scored = []
    for key in keys:
        allv = [v for p in PHASES for v in buckets[p][key]]
        if len(allv) < 10 or pstdev(allv) < 1e-12:
            continue
        meds = [med(p, key) for p in PHASES]
        scored.append(((max(meds) - min(meds)) / pstdev(allv), key))
    for score, key in sorted(scored, reverse=True):
        print(f"  {key:<15s} {score:.3f}")

    # 关键二元判别：拉升 vs 派发
    print("\n" + "=" * 78)
    print("拉升进攻 vs 派发出货（这两个最易混，且方向相反）")
    print("=" * 78)
    print(f"{'feature':<15s}{'拉升中位':>12s}{'派发中位':>12s}{'拉升q25':>12s}{'派发q75':>12s}")

    def q(phase, key, frac):
        seq = sorted(buckets[phase][key])
        if not seq:
            return float("nan")
        return seq[min(len(seq) - 1, int(len(seq) * frac))]

    for key in keys:
        print(
            f"{key:<15s}{med('markup', key):>12.4f}{med('distribute', key):>12.4f}"
            f"{q('markup', key, 0.25):>12.4f}{q('distribute', key, 0.75):>12.4f}"
        )


if __name__ == "__main__":
    main()
