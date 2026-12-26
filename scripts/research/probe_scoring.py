"""定位 market_maker.py 两个已确诊缺陷的根因。

缺陷 A：置信度饱和——conf=0.92 档真实命中率只有 38.9%，低于中档 62.3%。
缺陷 B：派发出货召回率 0%——427 个真实派发日，检测器只报出 5 次。

这个脚本只做观测，不修改任何代码。
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import group_by_item, load_market_data
from cs_quant.market_maker import analyze_main_force_layout

WARMUP = 60


def load_truth(path):
    truth = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


grouped = group_by_item(load_market_data(ROOT / "data" / "sim_main_force.csv"))
truth = load_truth(ROOT / "data" / "sim_main_force_truth.csv")
names = sorted(grouped)[:10]

# ---- 缺陷 A：置信度与 score 的关系 ----
print("=" * 76)
print("缺陷 A：置信度公式饱和")
print("=" * 76)
rows = []
for item_id in names:
    records = grouped[item_id]
    for index in range(WARMUP, len(records), 3):
        signal = analyze_main_force_layout(records[: index + 1], None, None)
        true_phase = truth.get((item_id, records[index].date.isoformat()))
        if not true_phase:
            continue
        rows.append(
            {
                "phase": signal.phase,
                "score": signal.score,
                "conf": signal.confidence,
                "n_ev": len(signal.evidence),
                "true": true_phase,
            }
        )

print(f"样本 {len(rows)}")
at_cap = [r for r in rows if r["conf"] >= 0.9199]
print(f"conf>=0.92 的样本: {len(at_cap)} ({len(at_cap) / len(rows):.1%})")
print("  这些样本的 score 分布:", sorted({r["score"] for r in at_cap}))
print("  这些样本的 evidence 条数:", Counter(r["n_ev"] for r in at_cap).most_common())
print("  -> score 从 1.2 到 4.0 全被压成同一个 0.92，置信度彻底失去分辨能力")

print("\nconf 与实际 score 的对应（按 score 分箱）:")
by_score = defaultdict(list)
for r in rows:
    by_score[round(r["score"], 1)].append(r["conf"])
for score in sorted(by_score):
    confs = by_score[score]
    print(f"  score={score:4.1f}  n={len(confs):4d}  conf均值={mean(confs):.3f}  "
          f"conf唯一值数={len(set(confs))}")

# ---- 缺陷 B：派发的三个子规则为何从不触发 ----
print("\n" + "=" * 76)
print("缺陷 B：派发出货召回率 0%")
print("=" * 76)
print("代码中的派发计分条件:")
print("  distribute += 1.8  需要 change_30d > 0.12 且 volume_ratio > 1.35")
print("  distribute += 0.9  需要 platform_spread > 0.20  (无 snapshot 时永远为 None)")
print("  distribute += 0.7  需要 cash_ratio < 0.55     (无 snapshot 时永远为 None)")
print("  -> 无跨平台快照时，派发最多只能拿到 1.8 分，且必须同时满足两个强条件\n")

dist_metrics = []
for item_id in names:
    records = grouped[item_id]
    for index in range(WARMUP, len(records)):
        if truth.get((item_id, records[index].date.isoformat())) != "distribute":
            continue
        signal = analyze_main_force_layout(records[: index + 1], None, None)
        dist_metrics.append(signal.metrics)

if dist_metrics:
    for key in ("change_7d", "change_30d", "volume_ratio_7d_30d", "supply_change_30d"):
        values = [m[key] for m in dist_metrics if m.get(key) is not None]
        if not values:
            continue
        hit = 0
        if key == "change_30d":
            hit = sum(1 for v in values if v > 0.12)
        elif key == "volume_ratio_7d_30d":
            hit = sum(1 for v in values if v > 1.35)
        print(f"  {key:22s} 中位数={sorted(values)[len(values) // 2]:+7.4f}  "
              f"满足阈值比例={hit / len(values):6.1%}")
    both = sum(
        1
        for m in dist_metrics
        if (m.get("change_30d") or 0) > 0.12 and (m.get("volume_ratio_7d_30d") or 0) > 1.35
    )
    print(f"\n  两个条件同时满足的真实派发日: {both}/{len(dist_metrics)} = {both / len(dist_metrics):.1%}")
    print("  -> 这就是召回率 0% 的直接原因：阈值组合在真实派发期几乎不成立")

# ---- 派发期到底长什么样（用真实标签直接看指标分布）----
print("\n" + "=" * 76)
print("各真实阶段的特征中位数（用于判断阈值应放在哪里）")
print("=" * 76)
stage_metrics = defaultdict(list)
for item_id in names:
    records = grouped[item_id]
    for index in range(WARMUP, len(records)):
        true_phase = truth.get((item_id, records[index].date.isoformat()))
        if not true_phase:
            continue
        signal = analyze_main_force_layout(records[: index + 1], None, None)
        stage_metrics[true_phase].append(signal.metrics)

keys = ("change_7d", "change_30d", "volume_ratio_7d_30d", "supply_change_30d")
print(f"{'阶段':<12s}" + "".join(f"{k:>22s}" for k in keys))
print("-" * 100)
order = ["quiet", "absorb", "markup", "distribute", "markdown"]
cn = {"quiet": "震荡观望", "absorb": "吸筹布局", "markup": "拉升进攻",
      "distribute": "派发出货", "markdown": "砸盘下行"}
for phase in order:
    values = stage_metrics.get(phase, [])
    if not values:
        continue
    cells = ""
    for key in keys:
        seq = sorted(m[key] for m in values if m.get(key) is not None)
        cells += f"{seq[len(seq) // 2]:>22.4f}" if seq else f"{'n/a':>22s}"
    print(f"{cn[phase]:<12s}{cells}")
