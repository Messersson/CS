"""生成带「已知主力机制」的对照数据集，用来检验主力检测器是否真的有效。

为什么必须做这件事？
因为 `data/sample_prices.csv` 是纯随机漫步 + 独立噪声合成的：
每个标的的成交量与价格之间没有因果关系，也没有任何"资金在操盘"的隐变量。
在这样的数据上检验 `market_maker.py`，无论结论是"有效"还是"无效"都没有意义
——检测器找不到一个根本不存在的东西，是数据的问题，不是算法的问题。

所以这里反过来做：先**注入**一个已知的因果机制，再问检测器能不能还原它。

机制（四段式战役，campaign）：
  震荡 quiet  →  吸筹 absorb  →  拉升 markup  →  派发 distribute  →  砸盘 markdown  →  震荡
  吸筹期：供给下降、成交放大、价格几乎不动（主力悄悄收筹码）
  拉升期：价格加速上行，成交继续放大
  派发期：价格高位滞涨、成交放大、供给回升（主力把筹码倒给散户）
  砸盘期：价格快速下跌，供给继续增加

关键点：**价格、成交量、供给三个序列都由同一个隐状态驱动**，
这正是"主力动向"可被观测的定义。如果检测器在这个数据上也找不到信号，
那就说明算法本身没有能力，而不是数据没有信号。

用法：
    python scripts/inject_main_force.py --out data/sim_main_force.csv
    python scripts/inject_main_force.py --out data/sim_null.csv --no-mechanism
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import MarketRecord, save_market_data

PHASES = ("quiet", "absorb", "markup", "distribute", "markdown")

# 每段的 (最短持续, 最长持续, 日均对数收益, 额外波动, 成交量倍数, 供给日变化率)
PHASE_PROFILE = {
    "quiet": (35, 70, 0.0000, 0.0, 1.00, -0.0002),
    "absorb": (18, 34, -0.0004, 0.0, 1.55, -0.0022),
    "markup": (14, 26, 0.0125, 0.004, 1.85, -0.0008),
    "distribute": (10, 20, 0.0016, 0.011, 2.05, 0.0018),
    "markdown": (10, 20, -0.0135, 0.008, 1.45, 0.0026),
}

NEXT_PHASE = {
    "quiet": "absorb",
    "absorb": "markup",
    "markup": "distribute",
    "distribute": "markdown",
    "markdown": "quiet",
}


@dataclass
class SimItem:
    item_id: str
    base_price: float
    daily_vol: float
    base_supply: float
    rarity: str


def _campaign_items(count: int) -> list[SimItem]:
    """构造标的池。波动率与流动性刻意做出差异，避免检测器只对某一档参数有效。"""
    rarities = ["Consumer Grade", "Industrial Grade", "Mil-Spec", "Restricted", "Classified", "Covert"]
    weights = [0.28, 0.22, 0.20, 0.15, 0.10, 0.05]
    items: list[SimItem] = []
    for index in range(count):
        rarity = rarities[index % len(rarities)]
        items.append(
            SimItem(
                item_id=f"Sim Skin {index:03d} ({rarity})",
                base_price=4.0 + (index % 17) * 6.5,
                daily_vol=0.010 + (index % 9) * 0.0016,
                base_supply=180 + (index % 11) * 95,
                rarity=rarity,
            )
        )
    _ = weights
    return items


def generate(
    days: int,
    count: int,
    seed: int,
    mechanism: bool,
    noise_mult: float = 1.0,
) -> tuple[list[MarketRecord], dict[str, list[str]]]:
    rng = random.Random(seed)
    items = _campaign_items(count)
    end = date.today()
    start = end - timedelta(days=days - 1)

    records: list[MarketRecord] = []
    truth: dict[str, list[str]] = {}

    for item in items:
        log_price = math.log(item.base_price)
        supply = item.base_supply
        phase = "quiet"
        remaining = rng.randint(*PHASE_PROFILE["quiet"][:2])
        truth[item.item_id] = []
        # 累计位移，防止长期漂移把价格带得离谱
        anchor = log_price

        for day in range(days):
            if mechanism and remaining <= 0:
                phase = NEXT_PHASE[phase]
                remaining = rng.randint(*PHASE_PROFILE[phase][:2])
            remaining -= 1
            truth[item.item_id].append(phase if mechanism else "quiet")

            profile = PHASE_PROFILE[phase] if mechanism else PHASE_PROFILE["quiet"]
            _, _, drift, extra_vol, vol_mult, supply_rate = profile

            # 价格：机制漂移 + 噪声。噪声本身也随阶段放大（派发期换手剧烈）。
            # noise_mult 用来生成难度不同的数据集：
            # 真实市场噪声远大于这里的基础设定，只有在多个噪声档上都成立的
            # 结论才值得相信。
            shock = rng.gauss(0, (item.daily_vol + extra_vol) * noise_mult)
            log_price += drift + shock
            # 拉回锚点，避免 420 天里漂移到不真实的价格水平
            log_price += (anchor - log_price) * 0.004
            price = max(math.exp(log_price), item.base_price * 0.35, 0.5)

            # 供给：由阶段驱动。吸筹期持续下降是"筹码被吸走"的可观测痕迹。
            supply = max(supply * (1 + supply_rate + rng.gauss(0, 0.0025 * noise_mult)), 30)

            # 成交量：与阶段挂钩，且对当日涨跌幅有正向敏感（放量下跌也放量）
            intensity = vol_mult * (1 + 0.012 * abs(drift) / max(item.daily_vol, 1e-6))
            volume = max(
                supply * 0.011 * intensity * (1 + rng.gauss(0, 0.18 * noise_mult)),
                1.0,
            )

            records.append(
                MarketRecord(
                    item_id=item.item_id,
                    date=start + timedelta(days=day),
                    price=price,
                    volume=volume,
                    supply=supply,
                    rarity=item.rarity,
                    sentiment=max(-1.0, min(1.0, shock / max(item.daily_vol, 1e-6) * 0.35)),
                    steam_index=100.0,
                )
            )

    return records, truth


def save_truth(path: Path, truth: dict[str, list[str]], days: int) -> None:
    """把每日真实阶段落盘。没有 ground truth 就无法计算检测器的准确率。"""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    end = date.today()
    start = end - timedelta(days=days - 1)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item_id", "date", "true_phase"])
        for item_id, phases in truth.items():
            for offset, phase in enumerate(phases):
                writer.writerow([item_id, (start + timedelta(days=offset)).isoformat(), phase])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "data" / "sim_main_force.csv"))
    parser.add_argument("--truth-out", default=None, help="真实阶段 CSV 路径（默认与 --out 同目录）")
    parser.add_argument("--days", type=int, default=420)
    parser.add_argument("--items", type=int, default=40)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--no-mechanism", action="store_true", help="生成无主力机制的对照集（纯噪声）")
    parser.add_argument(
        "--noise", type=float, default=1.0,
        help="噪声倍数。1.0 是基础难度，2~4 接近真实市场的信噪比。",
    )
    args = parser.parse_args()

    records, truth = generate(
        args.days, args.items, args.seed, not args.no_mechanism, args.noise
    )
    save_market_data(args.out, records)
    truth_path = Path(args.truth_out) if args.truth_out else Path(args.out).with_name(
        Path(args.out).stem + "_truth.csv"
    )
    save_truth(truth_path, truth, args.days)

    counts: dict[str, int] = {}
    for phases in truth.values():
        for phase in phases:
            counts[phase] = counts.get(phase, 0) + 1
    total = sum(counts.values()) or 1
    mode = "NULL(无机制)" if args.no_mechanism else "MECHANISM(含机制)"
    print(f"[{mode}] wrote {args.out}  items={args.items} days={args.days} rows={len(records)}")
    print(f"           truth -> {truth_path}")
    for phase in PHASES:
        share = counts.get(phase, 0) / total
        print(f"  {phase:11s} {counts.get(phase, 0):7d}  {share:6.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
