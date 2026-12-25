"""模型可信度诊断：多标的 × 多折 × 随机漫步基准。

这不是单元测试，而是上线前的「体检」脚本。它回答一个必须回答的问题：

    这些模型相对随机漫步，究竟是真有预测力，还是只是在拟合噪声？

输出每个模型的：样本外 MAPE、随机漫步 MAPE、相对超额、方向命中率、
胜出折数占比。任何「平均跑不赢随机漫步」或「胜率不到一半」的模型，
在生产配置里都不应该拿到权重。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.config import DEFAULT_DATA_FILE
from cs_quant.calibration import walk_forward_coverage
from cs_quant.data import group_by_item, load_market_data
from cs_quant.metrics import mape, path_directional_accuracy
from cs_quant.models import create_model, model_ids

DEFAULT_MODELS = [
    "naive",
    "ma",
    "ets",
    "arima",
    "theta",
    "mean_reversion",
    "kalman",
    "garch",
    "ridge",
    "knn",
    "random_forest",
    "ensemble",
]


def evaluate(
    records,
    model_id: str,
    horizon: int = 14,
    folds: int = 4,
    min_train: int = 120,
) -> dict[str, float] | None:
    n = len(records)
    if n < min_train + horizon + 5:
        return None

    model_errors: list[float] = []
    baseline_errors: list[float] = []
    directions: list[float] = []
    diffs: list[float] = []
    wins = 0

    span = n - min_train - horizon
    if span <= 0:
        return None
    step = max(1, span // folds)

    for offset in range(0, span, step):
        train_end = min_train + offset
        if train_end + horizon > n:
            break
        train = records[:train_end]
        test = records[train_end : train_end + horizon]
        actual = [row.price for row in test]
        anchor = train[-1].price
        try:
            predictions = create_model(model_id).fit(train).predict(len(test))
        except Exception:
            continue
        if any(value <= 0 for value in predictions):
            continue

        model_error = mape(actual, predictions)
        baseline_error = mape(actual, [anchor] * len(actual))
        model_errors.append(model_error)
        baseline_errors.append(baseline_error)
        diffs.append(baseline_error - model_error)
        directions.append(path_directional_accuracy(actual, predictions))
        if model_error < baseline_error:
            wins += 1

    if not model_errors:
        return None

    avg_model = mean(model_errors)
    avg_base = mean(baseline_errors)
    # 配对 t 检验：只有显著为正，才算真有预测力。
    if len(diffs) > 1:
        sd = pstdev(diffs)
        t_stat = mean(diffs) / (sd / len(diffs) ** 0.5) if sd > 1e-12 else 0.0
    else:
        t_stat = 0.0
    return {
        "mape": avg_model,
        "baseline_mape": avg_base,
        "edge": (avg_base - avg_model) / avg_base if avg_base else 0.0,
        "direction": mean(directions),
        "win_rate": wins / len(model_errors),
        "t_stat": t_stat,
        "folds": float(len(model_errors)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Model credibility diagnostic")
    parser.add_argument("--data", default=str(DEFAULT_DATA_FILE))
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--items", type=int, default=8, help="0 = all items")
    parser.add_argument("--models", default="", help="comma separated model ids")
    parser.add_argument(
        "--coverage", type=int, default=1, help="1 = 同时体检预测区间覆盖率"
    )
    args = parser.parse_args()

    grouped = group_by_item(load_market_data(args.data))
    items = sorted(grouped)
    if args.items:
        items = items[: args.items]
    models = [m.strip() for m in args.models.split(",") if m.strip()] or DEFAULT_MODELS
    models = [m for m in models if m in model_ids()]

    print(f"items={len(items)} horizon={args.horizon} folds={args.folds}")
    print(
        f"{'model':16s} {'mape':>8s} {'rw_mape':>8s} {'edge':>8s} "
        f"{'t':>6s} {'dir':>6s} {'win':>6s} {'n':>4s}"
    )
    print("-" * 74)

    summary: dict[str, list[dict[str, float]]] = {model: [] for model in models}
    for item_id in items:
        records = grouped[item_id]
        for model_id in models:
            result = evaluate(records, model_id, args.horizon, args.folds)
            if result:
                summary[model_id].append(result)

    rows: list[tuple[float, str, dict[str, float]]] = []
    for model_id in models:
        results = summary[model_id]
        if not results:
            continue
        aggregated = {key: mean(row[key] for row in results) for key in results[0]}
        aggregated["items"] = float(len(results))
        # 标的层面的 t：把每个标的的 edge 当成一个样本，
        # 检验「跨标的平均 edge 是否显著为正」。
        # 这是比单标的内折 t 更严格的判据：不仅要在一只饰品上成立，
        # 还要在不同饰品之间普遍成立。
        edge_values = [row["edge"] for row in results]
        if len(edge_values) > 1:
            sd = pstdev(edge_values)
            aggregated["t_across_items"] = (
                mean(edge_values) / (sd / len(edge_values) ** 0.5) if sd > 1e-12 else 0.0
            )
        else:
            aggregated["t_across_items"] = 0.0
        rows.append((aggregated["edge"], model_id, aggregated))

    rows.sort(key=lambda row: -row[0])
    for edge, model_id, agg in rows:
        print(
            f"{model_id:16s} {agg['mape']:8.4f} {agg['baseline_mape']:8.4f} "
            f"{agg['edge']:+8.1%} {agg['t_across_items']:+6.2f} {agg['direction']:6.2f} "
            f"{agg['win_rate']:6.1%} {int(agg['items']):4d}"
        )

    print("-" * 74)

    # 区间诚实度：报 90% 就必须真的覆盖 90%，否则实盘会低估风险。
    if args.coverage:
        print("区间覆盖率（目标 90%）:")
        print(f"{'model':16s} {'经验覆盖':>10s} {'旧法1.65σ':>10s} {'平均带宽':>10s}")
        for model_id in models:
            coverages = []
            for item_id in items[: min(len(items), 6)]:
                try:
                    coverages.append(walk_forward_coverage(grouped[item_id], model_id))
                except Exception:
                    continue
            if not coverages:
                continue
            print(
                f"{model_id:16s} "
                f"{mean(c['empirical_coverage'] for c in coverages):10.1%} "
                f"{mean(c['nominal_coverage'] for c in coverages):10.1%} "
                f"{mean(c['avg_relative_width'] for c in coverages):10.1%}"
            )
        print("-" * 74)

    winners = [
        row
        for row in rows
        if row[0] > 0.01 and row[2]["win_rate"] >= 0.6 and row[2]["t_across_items"] > 2.0
    ]
    if winners:
        print("可信候选（edge>1% 且胜率>=60% 且跨标的 t>2）: " + ", ".join(r[1] for r in winners))
    else:
        print("警告：没有任何模型显著优于随机漫步，此时系统不应给出方向性交易信号。")
        print("      这不是模型不够多，而是日频价格本身就是随机漫步——")
        print("      单序列预测已到理论下限，继续调参只会拟合噪声。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
