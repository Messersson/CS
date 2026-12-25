from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import group_by_item, load_market_data
from cs_quant.metrics import directional_accuracy, mae, mape, rmse
from cs_quant.models import create_model, model_ids


def evaluate_model(records, model_id: str, horizon: int, windows: int) -> dict[str, float]:
    actual: list[float] = []
    predicted: list[float] = []
    previous: list[float] = []
    max_windows = min(windows, max(0, (len(records) - 90) // horizon))
    for window in range(max_windows, 0, -1):
        split = len(records) - window * horizon
        train = records[:split]
        test = records[split : split + horizon]
        if len(train) < 90 or len(test) < horizon:
            continue
        forecast = create_model(model_id).fit(train).predict(horizon)
        actual.extend(row.price for row in test)
        predicted.extend(forecast)
        previous.extend([train[-1].price] + [row.price for row in test[:-1]])
    return {
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "directional_accuracy": directional_accuracy(previous, actual, predicted),
    }


def run_benchmark(data_file: Path, models: list[str], horizon: int, windows: int, item_limit: int):
    grouped = group_by_item(load_market_data(data_file))
    item_ids = sorted(grouped)
    if item_limit > 0 and len(item_ids) > item_limit:
        if item_limit == 1:
            item_ids = [item_ids[len(item_ids) // 2]]
        else:
            item_ids = [
                item_ids[round(index * (len(item_ids) - 1) / (item_limit - 1))]
                for index in range(item_limit)
            ]

    aggregate: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for item_index, item_id in enumerate(item_ids, start=1):
        for model_id in models:
            scores = evaluate_model(grouped[item_id], model_id, horizon, windows)
            for metric, value in scores.items():
                aggregate[model_id][metric].append(value)
        print(f"[{item_index:>3}/{len(item_ids)}] {item_id}", flush=True)

    rows = []
    for model_id in models:
        scores = aggregate[model_id]
        rows.append(
            {
                "model_id": model_id,
                "mape": mean(scores["mape"]) if scores["mape"] else 0.0,
                "rmse": mean(scores["rmse"]) if scores["rmse"] else 0.0,
                "directional_accuracy": mean(scores["directional_accuracy"])
                if scores["directional_accuracy"]
                else 0.0,
            }
        )
    rows.sort(key=lambda row: (row["mape"], -row["directional_accuracy"]))
    print("\nmodel                 MAPE       mean RMSE  direction")
    print("-" * 58)
    for row in rows:
        print(
            f"{row['model_id']:<20} {row['mape']:>8.3%} "
            f"{row['rmse']:>13.3f} {row['directional_accuracy']:>9.2%}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-item rolling-origin model benchmarks.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sample_prices.csv")
    parser.add_argument("--models", default="naive,arima,kalman,theta,ridge,return_stack,ensemble")
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--items", type=int, default=12)
    args = parser.parse_args()
    requested = [value.strip() for value in args.models.split(",") if value.strip()]
    invalid = sorted(set(requested) - set(model_ids()))
    if invalid:
        parser.error(f"unknown model ids: {', '.join(invalid)}")
    run_benchmark(args.data, requested, args.horizon, args.windows, args.items)


if __name__ == "__main__":
    main()
