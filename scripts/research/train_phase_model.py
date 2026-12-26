"""训练学习式主力阶段模型，并做严格的按时间前推验证。

关键约束（违反任何一条，指标都会虚高）：

  1. **按时间前推，绝不随机切分。** 同一场战役的相邻交易日特征几乎相同，
     随机切分等于把测试样本的"邻居"放进训练集，命中率会虚高十几个点。
  2. **标准化统计量只来自训练段。** 用全样本均值方差会把未来分布泄漏进去。
  3. **每折重新拟合**，不复用上一折的权重。

用法：
    # 用注入机制的合成数据训练（默认）
    python scripts/train_phase_model.py --data data/sim_n3.0.csv

    # 用真实历史数据训练（实盘前必须换成这个）
    python scripts/train_phase_model.py --data data/sample_prices.csv --truth data/real_truth.csv

    # 只做验证、不落盘
    python scripts/train_phase_model.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.config import DATA_DIR
from cs_quant.data import group_by_item, load_market_data
from cs_quant.phase_model import (
    DIRECTION,
    FEATURE_NAMES,
    MIN_TRAIN_SAMPLES,
    PHASES,
    PHASE_CN,
    build_dataset,
    train_phase_model,
)

DEFAULT_MODEL_PATH = DATA_DIR / "phase_model.json"


def load_truth(path: Path) -> dict[tuple[str, str], str]:
    truth: dict[tuple[str, str], str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


def walk_forward_eval(x: np.ndarray, y: np.ndarray, folds: int = 5) -> list[dict[str, float]]:
    n = len(x)
    start = max(MIN_TRAIN_SAMPLES, int(n * 0.35))
    span = (n - start) // folds
    results = []
    for f in range(folds):
        lo = start + f * span
        hi = n if f == folds - 1 else lo + span
        if hi - lo < 40 or lo < MIN_TRAIN_SAMPLES:
            continue
        model, metrics = train_phase_model(x[:lo], y[:lo], holdout_frac=0.20)
        if model is None:
            continue
        correct = 0
        dir_hits = 0
        total = 0
        for i in range(lo, hi):
            phase, conf, _ = model.predict(list(x[i]))
            idx = PHASES.index(phase)
            total += 1
            if idx == y[i]:
                correct += 1
            if DIRECTION[phase] == DIRECTION[PHASES[y[i]]]:
                dir_hits += 1
        if not total:
            continue
        results.append(
            {
                "fold": float(f),
                "accuracy": correct / total,
                "direction_accuracy": dir_hits / total,
                "n": float(total),
                "train_acc": metrics.get("accuracy", 0.0),
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR / "sim_n3.0.csv"))
    parser.add_argument("--truth", default=None, help="真实标签 CSV；默认用 <data>_truth.csv")
    parser.add_argument("--model-out", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="只验证，不写模型文件")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"数据不存在: {data_path}")
        return 1
    truth_path = Path(args.truth) if args.truth else data_path.with_name(
        data_path.stem + "_truth.csv"
    )
    if not truth_path.exists():
        print(f"缺少真实标签: {truth_path}")
        print("提示：学习式模型必须有标签。真实数据上需要人工或规则标注阶段，")
        print("      或者用 scripts/inject_main_force.py 生成的 _truth.csv。")
        return 1

    grouped = group_by_item(load_market_data(data_path))
    truth = load_truth(truth_path)
    x, y, keys = build_dataset(grouped, truth)
    if y is None or len(x) == 0:
        print("样本为空")
        return 1

    print(f"数据: {data_path.name}")
    print(f"标的={len(grouped)}  样本={len(x)}  特征={len(FEATURE_NAMES)}")
    counts = np.bincount(y, minlength=len(PHASES))
    print("阶段分布: " + ", ".join(f"{PHASE_CN[p]}={counts[i]}" for i, p in enumerate(PHASES)))

    print(f"\n按时间前推验证（{args.folds} 折，每折重新拟合）：")
    print(f"  {'fold':>4s} {'训练':>7s} {'测试':>7s} {'命中率':>8s} {'方向命中':>9s}")
    print("  " + "-" * 40)
    folds = walk_forward_eval(x, y, args.folds)
    if not folds:
        print("  样本不足以做前推验证")
        return 1
    for row in folds:
        print(
            f"  {int(row['fold']):4d} {int(row['n']) + 0:7d} {int(row['n']):7d} "
            f"{row['accuracy']:8.1%} {row['direction_accuracy']:9.1%}"
        )
    mean_acc = sum(r["accuracy"] for r in folds) / len(folds)
    mean_dir = sum(r["direction_accuracy"] for r in folds) / len(folds)
    print("  " + "-" * 40)
    print(f"  平均      {'':7s} {'':7s} {mean_acc:8.1%} {mean_dir:9.1%}")

    # 全量训练最终模型（校准集用尾部 30%）
    model, metrics = train_phase_model(x, y, trained_on=data_path.name)
    if model is None:
        print(f"\n训练失败: {metrics}")
        return 1
    print(f"\n最终模型: 样本={int(metrics['samples'])}  "
          f"训练段命中={metrics['accuracy']:.1%}  "
          f"校准箱={int(metrics['calibration_bins'])}")

    if args.dry_run:
        print("\n--dry-run：未写入模型文件")
        return 0

    model.save(args.model_out)
    print(f"已写入 {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
