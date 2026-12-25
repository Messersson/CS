"""参数敏感性扫描：确认阈值不是"在单个数据集上凑出来的最优解"。

过拟合的典型症状：参数动一点，指标就崩。稳健的参数会有一段平台区，
在平台区内怎么调都差不多。如果只在某个精确值上最好，说明拟合的是噪声。

扫两个参数：
  QUIET_THRESHOLD  低于它判为「震荡观望」
  MIN_MARGIN       领先幅度不足时不下结论
"""

from __future__ import annotations

import csv
import importlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cs_quant.market_maker as mm
from cs_quant.data import group_by_item, load_market_data

WARMUP = 60
CN = {"quiet": "震荡观望", "absorb": "吸筹布局", "markup": "拉升进攻",
      "distribute": "派发出货", "markdown": "砸盘下行"}
# 注意：detector 输出的 phase 是中文字符串，方向映射必须以中文为键，
# 否则 .get() 全部落到默认值，方向指标会恒定不变（这个坑踩过一次）。
DIRECTION = {
    "震荡观望": "flat", "吸筹布局": "bull", "拉升进攻": "bull",
    "派发出货": "bear", "砸盘下行": "bear",
    "quiet": "flat", "absorb": "bull", "markup": "bull",
    "distribute": "bear", "markdown": "bear",
}


def load_truth(path):
    truth = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


def evaluate(grouped, truth, horizon=14):
    pairs = []
    fwds = []
    for item_id in sorted(grouped)[:8]:
        records = grouped[item_id]
        for index in range(WARMUP, len(records)):
            true_phase = truth.get((item_id, records[index].date.isoformat()))
            if not true_phase:
                continue
            sig = mm.analyze_main_force_layout(records[: index + 1], None, None)
            pairs.append((true_phase, sig.phase, sig.confidence))
            if index + horizon < len(records) and records[index].price > 0:
                fwds.append((sig.phase, records[index + horizon].price / records[index].price - 1))

    acc = sum(1 for t, p, _ in pairs if CN[t] == p) / len(pairs)
    dir_acc = sum(1 for t, p, _ in pairs if DIRECTION.get(t, "flat") == DIRECTION.get(p, "flat")) / len(pairs)

    # 命中率的「相对信息量」：命中率减去多数类基线，避免被类别不平衡欺骗
    true_dist = Counter(t for t, _, _ in pairs)
    majority = max(true_dist.values()) / len(pairs)
    lift = acc - majority

    # 置信度单调性：最高三分之一 vs 最低三分之一的命中率差
    ordered = sorted(zip(pairs, [CN[t] == p for t, p, _ in pairs]), key=lambda x: x[0][2])
    n = len(ordered)
    low_hit = sum(1 for _, ok in ordered[: n // 3] if ok) / max(1, n // 3)
    high_hit = sum(1 for _, ok in ordered[-(n // 3):] if ok) / max(1, n // 3)

    # 方向性收益：看多组与看空组的前视收益差（这才是能不能赚钱的指标）
    by_dir = defaultdict(list)
    for phase_cn, ret in fwds:
        by_dir[DIRECTION.get(phase_cn, "flat")].append(ret)
    bull = mean(by_dir["bull"]) if by_dir["bull"] else 0.0
    bear = mean(by_dir["bear"]) if by_dir["bear"] else 0.0
    spread = bull - bear

    return {
        "acc": acc, "dir": dir_acc, "lift": lift,
        "conf_gap": high_hit - low_hit, "spread": spread,
        "n": len(pairs),
    }


def main():
    data = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sim_main_force.csv"
    grouped = group_by_item(load_market_data(data))
    truth = load_truth(data.with_name(data.stem + "_truth.csv"))

    print(f"数据: {data.name}  标的={min(8, len(grouped))}")
    print("主指标 spread = 看多组前视收益 - 看空组前视收益（越大越好，直接对应可赚空间）")
    print()

    for quiet in (0.85, 1.05, 1.25, 1.45):
        row = []
        for margin in (0.00, 0.08, 0.15, 0.22, 0.30):
            mm.QUIET_THRESHOLD = quiet
            mm.MIN_MARGIN = margin
            r = evaluate(grouped, truth)
            row.append(r)
        print(f"QUIET_THRESHOLD={quiet}")
        print("  MIN_MARGIN   " + "".join(f"{m:>9.2f}" for m in (0.00, 0.08, 0.15, 0.22, 0.30)))
        print("  5类命中率    " + "".join(f"{r['acc']:>9.1%}" for r in row))
        print("  方向命中率   " + "".join(f"{r['dir']:>9.1%}" for r in row))
        print("  相对基线提升 " + "".join(f"{r['lift']:>+9.1%}" for r in row))
        print("  置信度落差   " + "".join(f"{r['conf_gap']:>+9.1%}" for r in row))
        print("  多空收益差   " + "".join(f"{r['spread']:>+9.2%}" for r in row))
        print()

    mm.QUIET_THRESHOLD = 1.05
    mm.MIN_MARGIN = 0.15


if __name__ == "__main__":
    main()
