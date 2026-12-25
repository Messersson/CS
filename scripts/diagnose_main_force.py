"""主力检测器的三层诊断：机制是否存在 / 检测器能否识别 / 置信度是否有意义。

第 1 层（机制检验）：在**真实阶段标签**上做条件收益统计。
    如果「吸筹 → 后续上涨、派发 → 后续下跌」这个机制在数据里成立，
    条件收益应该有显著差异。这一层不涉及任何算法，是在检验数据本身。

第 2 层（识别检验）：用 `analyze_main_force_layout` 逐日打分，
    与真实标签对比算命中率 / 混淆矩阵 / 三分类以上的一致性。
    随机猜测的基线要一起给出，否则"准确率 40%"听起来还行、实际毫无信息量。

第 3 层（置信度检验）：检测器自报的 confidence 是否与真实命中率正相关。
    如果高置信度组和低置信度组命中率一样，那 confidence 是装饰品，
    用它做仓位管理会直接放大风险。

用法：
    python scripts/diagnose_main_force.py --data data/sim_main_force.csv
    python scripts/diagnose_main_force.py --data data/sim_null.csv     # 对照：应无信号
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import group_by_item, load_market_data
from cs_quant.market_maker import analyze_main_force_layout

PHASE_CN = {
    "quiet": "震荡观望",
    "absorb": "吸筹布局",
    "markup": "拉升进攻",
    "distribute": "派发出货",
    "markdown": "砸盘下行",
}
CN_TO_EN = {v: k for k, v in PHASE_CN.items()}

WARMUP = 60  # 检测器需要 30 日窗口，留足预热期


def load_truth(path: Path) -> dict[tuple[str, object], str]:
    truth: dict[tuple[str, object], str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


def forward_return(records, index: int, horizon: int) -> float | None:
    if index + horizon >= len(records):
        return None
    start = records[index].price
    end = records[index + horizon].price
    if start <= 0:
        return None
    return end / start - 1.0


def t_stat(values: list[float], horizon: int = 1) -> float:
    """重叠窗口修正后的 t 值。

    逐日采样但用 horizon 日前视收益，相邻样本共享绝大部分价格路径，
    彼此高度相关。直接算 t 会把有效样本数高估约 horizon 倍，
    标准误被压小 sqrt(horizon) 倍，于是「噪声」也能算出 t=3.5。
    这里按 sqrt(horizon) 放大标准误，得到保守但仍可比的 t。

    这个坑之前踩过：20 标的时「砸盘下行 −0.90%」看起来有预测力，
    扩到 40 标的就翻成 +0.65%——小样本 + 重叠窗口一起制造的幻觉。
    """
    if len(values) < 3:
        return 0.0
    sd = pstdev(values)
    if sd < 1e-12:
        return 0.0
    return mean(values) / (sd / math.sqrt(len(values))) / math.sqrt(max(1, horizon))


def layer1_mechanism(grouped, truth, horizon: int) -> dict[str, float]:
    """机制检验：真实阶段 → 前视收益。"""
    buckets: dict[str, list[float]] = defaultdict(list)
    for item_id, records in grouped.items():
        for index in range(WARMUP, len(records)):
            phase = truth.get((item_id, records[index].date.isoformat()))
            if not phase:
                continue
            ret = forward_return(records, index, horizon)
            if ret is None:
                continue
            buckets[phase].append(ret)

    all_rets = [value for values in buckets.values() for value in values]
    base = mean(all_rets) if all_rets else 0.0

    print(f"\n=== 第 1 层：机制是否存在于数据（真实阶段 → {horizon} 日前视收益）===")
    print(f"{'真实阶段':<12s} {'n':>6s} {'均值':>9s} {'超额':>9s} {'t值':>7s} {'胜率':>7s}")
    print("-" * 58)
    result: dict[str, float] = {}
    for phase in ("quiet", "absorb", "markup", "distribute", "markdown"):
        rets = buckets.get(phase, [])
        if len(rets) < 5:
            continue
        excess = mean(rets) - base
        # 单样本 t 检验用原收益的尺度；超额的标准误与均值相同
        t = t_stat(rets, horizon)
        win = sum(1 for r in rets if r > 0) / len(rets)
        result[phase] = excess
        print(
            f"{PHASE_CN[phase]:<12s} {len(rets):6d} {mean(rets):+9.4f} "
            f"{excess:+9.4f} {t:+7.2f} {win:7.1%}"
        )
    print(f"{'基准':<12s} {len(all_rets):6d} {base:+9.4f}")
    return result


def layer2_recognition(grouped, truth, horizon: int) -> dict[str, object]:
    """识别检验：检测器输出 vs 真实标签。"""
    pairs: list[tuple[str, str, float]] = []  # (true_en, pred_cn, confidence)
    for item_id, records in grouped.items():
        for index in range(WARMUP, len(records)):
            date_key = (item_id, records[index].date.isoformat())
            true_phase = truth.get(date_key)
            if not true_phase:
                continue
            signal = analyze_main_force_layout(records[: index + 1], None, None)
            pairs.append((true_phase, signal.phase, signal.confidence))

    print(f"\n=== 第 2 层：检测器能否识别真实阶段（n={len(pairs)}）===")
    if not pairs:
        print("无可用样本")
        return {"accuracy": 0.0, "n": 0}

    # 5 类命中率 vs 随机基线（按各类真实占比的多数类基线）
    correct = sum(1 for t, p, _ in pairs if PHASE_CN[t] == p)
    acc = correct / len(pairs)
    true_counts = Counter(t for t, _, _ in pairs)
    pred_counts = Counter(CN_TO_EN.get(p, "quiet") for _, p, _ in pairs)
    majority = max(true_counts.values()) / len(pairs)

    print(f"逐日 5 类命中率 : {acc:6.1%}")
    print(f"多数类基线     : {majority:6.1%}   <- 全猜最常见的阶段就能达到")
    print(f"真实阶段分布   : " + ", ".join(f"{PHASE_CN[k]}={v}" for k, v in true_counts.most_common()))
    print(f"检测器输出分布 : " + ", ".join(f"{PHASE_CN.get(k, k)}={v}" for k, v in pred_counts.most_common()))

    print(f"\n混淆矩阵（行=真实，列=检测器）:")
    headers = ["quiet", "absorb", "markup", "distribute", "markdown"]
    print(f"{'':<12s}" + "".join(f"{PHASE_CN[h]:>10s}" for h in headers))
    matrix = {h: Counter() for h in headers}
    for t, p, _ in pairs:
        matrix[t][CN_TO_EN.get(p, "quiet")] += 1
    for h in headers:
        row_total = sum(matrix[h].values()) or 1
        cells = "".join(f"{matrix[h][k] / row_total:>9.1%} " for k in headers)
        print(f"{PHASE_CN[h]:<12s}{cells}")

    # 方向性检验：把 5 类压成 看多/看空/中性，这是实盘真正用得上的粒度
    def to_direction(phase_en: str) -> str:
        if phase_en in ("markup",):
            return "bull"
        if phase_en in ("markdown", "distribute"):
            return "bear"
        if phase_en == "absorb":
            return "bull"
        return "flat"

    dir_correct = sum(1 for t, p, _ in pairs if to_direction(t) == to_direction(CN_TO_EN.get(p, "quiet")))
    print(f"\n压成方向（多/空/中性）命中率: {dir_correct / len(pairs):6.1%}")

    # 关键：按检测器预测分组的真实超额收益。若检测器有信息量，
    # 「拉升进攻」组的真实前视收益应显著高于「砸盘下行」组。
    print(f"\n按检测器输出分组的真实 {horizon} 日前视收益:")
    by_pred: dict[str, list[float]] = defaultdict(list)
    for item_id, records in grouped.items():
        for index in range(WARMUP, len(records)):
            date_key = (item_id, records[index].date.isoformat())
            if date_key not in truth:
                continue
            ret = forward_return(records, index, horizon)
            if ret is None:
                continue
            signal = analyze_main_force_layout(records[: index + 1], None, None)
            by_pred[signal.phase].append(ret)
    base = mean([r for v in by_pred.values() for r in v]) if by_pred else 0.0
    print(f"{'检测器输出':<12s} {'n':>6s} {'均值':>9s} {'超额':>9s} {'t值':>7s}")
    print("-" * 48)
    for phase_cn in ("吸筹布局", "拉升进攻", "派发出货", "砸盘下行", "震荡观望"):
        rets = by_pred.get(phase_cn, [])
        if len(rets) < 5:
            continue
        print(
            f"{phase_cn:<12s} {len(rets):6d} {mean(rets):+9.4f} "
            f"{mean(rets) - base:+9.4f} {t_stat(rets, horizon):+7.2f}"
        )
    print(f"{'基准':<12s} {sum(len(v) for v in by_pred.values()):6d} {base:+9.4f}")

    return {"accuracy": acc, "n": len(pairs), "pairs": pairs}


def layer3_confidence(pairs: list[tuple[str, str, float]], accepted: list[bool]) -> None:
    """置信度检验：高 confidence 是否对应高真实命中率。"""
    if not pairs:
        return
    print("\n=== 第 3 层：置信度是否有区分度 ===")
    ordered = sorted(zip(pairs, accepted), key=lambda x: x[0][2])
    n = len(ordered)
    buckets = [(0, n // 3), (n // 3, 2 * n // 3), (2 * n // 3, n)]
    labels = ["低置信度", "中置信度", "高置信度"]
    print(f"{'分组':<10s} {'n':>6s} {'conf范围':>16s} {'真实命中率':>11s}")
    print("-" * 48)
    for label, (lo, hi) in zip(labels, buckets):
        chunk = ordered[lo:hi]
        if not chunk:
            continue
        conf_lo = chunk[0][0][2]
        conf_hi = chunk[-1][0][2]
        hit = sum(1 for _, ok in chunk if ok) / len(chunk)
        print(f"{label:<10s} {len(chunk):6d} {conf_lo:7.3f}~{conf_hi:6.3f} {hit:11.1%}")

    # Spearman 相关：confidence 与是否命中
    confs = [p[2] for p, _ in ordered]
    hits = [1.0 if ok else 0.0 for _, ok in ordered]
    rank_conf = _rank(confs)
    rank_hit = _rank(hits)
    mc, mh = mean(rank_conf), mean(rank_hit)
    num = sum((a - mc) * (b - mh) for a, b in zip(rank_conf, rank_hit))
    den = math.sqrt(sum((a - mc) ** 2 for a in rank_conf) * sum((b - mh) ** 2 for b in rank_hit))
    rho = num / den if den > 1e-12 else 0.0
    print(f"confidence 与命中的 Spearman 相关: {rho:+.4f}")
    if abs(rho) < 0.05:
        print("  -> 无区分度：confidence 不能用于仓位管理")


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for position, index in enumerate(order):
        ranks[index] = float(position)
    return ranks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "sim_main_force.csv"))
    parser.add_argument("--truth", default=None)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--items", type=int, default=12, help="参与检测的标的数（检测器较慢）")
    args = parser.parse_args()

    data_path = Path(args.data)
    truth_path = Path(args.truth) if args.truth else data_path.with_name(data_path.stem + "_truth.csv")
    if not truth_path.exists():
        print(f"缺少真实标签: {truth_path}")
        return 1

    grouped = group_by_item(load_market_data(data_path))
    names = sorted(grouped)[: args.items]
    grouped = {name: grouped[name] for name in names}
    truth = load_truth(truth_path)

    print(f"数据: {data_path.name}  标的={len(grouped)}  标签={truth_path.name}")
    layer1_mechanism(grouped, truth, args.horizon)
    info = layer2_recognition(grouped, truth, args.horizon)
    pairs = info.get("pairs") or []
    accepted = [PHASE_CN[t] == p for t, p, _ in pairs]
    layer3_confidence(pairs, accepted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
