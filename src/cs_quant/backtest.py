from __future__ import annotations

from math import sqrt
from statistics import mean, pstdev
from typing import Type

from .data import MarketRecord
from .metrics import (
    benjamini_hochberg_fdr,
    directional_accuracy,
    hit_rate_coverage,
    mae,
    mape,
    mase,
    one_sided_p_value,
    path_directional_accuracy,
    rmse,
    smape,
)
from .models.base import ForecastModel

#: 样本外样本少于这个数时，MAPE 本身不可信。
#: 实测：同一模型在不同 holdout 窗口上的 MAPE 变异系数达 50%~65%，
#: 28 个样本的均值标准误约 0.0034，而模型之间的真实差距常常只有 0.001。
#: 用这么少的样本排名，等价于抛硬币——所以必须把门槛提高。
#:
#: 40 的取值考虑了两类模型的实际折数：常规模型 8 折 × 14 天 = 112 个样本，
#: 重模型（随机森林/集成）为了控制耗时会自动减半到 4 折 = 56 个样本。
#: 把门槛设成 60 会让重模型永远无法通过，相当于变相禁用它们；
#: 设成 40 则两类模型都能进入评估，真正的筛选交给 t 检验。
MIN_TRUSTED_SAMPLES = 40

#: 至少要有这么多折，才能估计「折间波动」，从而做显著性检验。
MIN_TRUSTED_FOLDS = 4

HEAVY_MODEL_NAMES = {
    "EnsembleForecaster",
    "RandomForestForecaster",
    "ExtraTreesForecaster",
    "KernelSVRForecaster",
    "KNNPatternForecaster",
    "SklearnHGBForecaster",
}

INVALID_RESULT = {
    "mae": 0.0,
    "rmse": 0.0,
    "mape": 0.0,
    "directional_accuracy": 0.0,
    "sample_count": 0.0,
    "folds": 0.0,
    "valid": 0.0,
}


def _invalid() -> dict[str, float]:
    return dict(INVALID_RESULT)


def walk_forward_backtest(
    records: list[MarketRecord],
    model_cls: Type[ForecastModel],
    min_train: int = 120,
    max_steps: int = 12,
) -> dict[str, float]:
    """滚动前推回测：每次只用截止当日的数据拟合，再预测下一个点。

    这是最严格的评估（无前视、无重拟合泄漏），但每次都要重训模型，
    对树模型/集成模型代价高，所以只作为多折失败后的退化路径。
    """
    ordered = sorted(records, key=lambda record: record.date)
    if len(ordered) <= min_train + 2:
        return _invalid()

    if model_cls.__name__ in HEAVY_MODEL_NAMES:
        max_steps = min(max_steps, 2)
        min_train = max(60, min_train)

    start = max(min_train, len(ordered) - max_steps - 1)
    actual: list[float] = []
    predicted: list[float] = []
    previous: list[float] = []
    for index in range(start, len(ordered) - 1):
        try:
            model = model_cls().fit(ordered[: index + 1])
            forecast = model.predict(1)[0]
        except Exception:
            continue
        if forecast <= 0:
            continue
        predicted.append(forecast)
        actual.append(ordered[index + 1].price)
        previous.append(ordered[index].price)

    if not predicted:
        return _invalid()

    baseline = mape(actual, previous)
    result = {
        "mae": round(mae(actual, predicted), 4),
        "rmse": round(rmse(actual, predicted), 4),
        "mape": round(mape(actual, predicted), 4),
        "directional_accuracy": round(directional_accuracy(previous, actual, predicted), 4),
        "sample_count": float(len(predicted)),
        "folds": 1.0,
        "valid": 1.0,
        "baseline_mape": round(baseline, 4),
        # 单步回测没有折间信息，无法做显著性检验，保守地把 t 记为 0。
        "edge_t_stat": 0.0,
        "edge_std": 0.0,
    }
    result["skill_score"] = round(1.0 - result["mape"] / baseline if baseline else 0.0, 4)
    result["mape_improvement"] = result["skill_score"]
    return result


def build_folds(
    ordered: list[MarketRecord],
    *,
    horizon: int,
    folds: int,
    min_train: int,
    embargo: int = 0,
) -> list[tuple[list[MarketRecord], list[MarketRecord]]]:
    """按时间顺序切出若干 (train, test) 折（支持 embargo 隔离带防泄漏）。

    折设计要点：
      - train 窗口随时间推移而变长（expanding window），模拟真实使用中
        「历史不断累积」的情形；
      - ``embargo`` > 0 时在训练集尾部与测试集头部之间留出隔离带，
        防止多步标签在边界处出现信息重叠；
      - 折之间不重叠，且最后一折的 test 必须贴近数据尾部。
    """
    n = len(ordered)
    gap = max(0, int(embargo))
    if n < min_train + gap + horizon:
        return []

    span = n - min_train - gap - horizon
    if span < 0:
        return []

    if folds <= 1:
        test_start = n - horizon
        train_end = max(1, test_start - gap)
        return [(ordered[:train_end], ordered[test_start : test_start + horizon])]

    # 让最后一折刚好走到数据末尾，向前等距铺开。
    step = max(1, span // (folds - 1))
    out: list[tuple[list[MarketRecord], list[MarketRecord]]] = []
    for index in range(folds):
        train_end = min_train + index * step
        test_start = train_end + gap
        if index == folds - 1:
            test_start = n - horizon
            train_end = max(1, test_start - gap)
        if test_start + horizon > n:
            continue
        out.append((ordered[:train_end], ordered[test_start : test_start + horizon]))
    return out


def _paired_significance(diffs: list[float]) -> tuple[float, float]:
    """配对差的均值 t 统计量与标准差。

    为什么必须配对：不同折的市场难度差异极大（随机漫步 MAPE 在 2.6%~5.1%
    之间波动），直接比较两个模型的平均 MAPE 会把「折的难度」混进结果。
    配对后差分只保留「同一折下两个模型的相对表现」，噪声小得多。
    """
    if len(diffs) < 2:
        return 0.0, 0.0
    avg = mean(diffs)
    sd = pstdev(diffs)
    if sd <= 1e-12:
        return 0.0, 0.0
    return avg / (sd / sqrt(len(diffs))), sd


def fast_holdout_backtest(
    records: list[MarketRecord],
    model_cls: Type[ForecastModel],
    holdout: int = 14,
    folds: int = 8,
    min_train: int = 150,
    residual_sink: list[tuple[float, float, int, float]] | None = None,
) -> dict[str, float]:
    """多折滚动 holdout 评估（当前主评估器）。

    演进历史与每一步的动机：

    1. 最初是单折 holdout，且异常时直接返回全 0 指标，
       于是「训练失败 / 样本不足」的模型 MAPE=0，被 pipeline 排成最优模型。
    2. 后来改成 3 折，并引入 valid 标记。
    3. 现在发现 3 折仍然不够：真实可用折只有 2 个、共 28 个样本，
       而随机漫步 MAPE 的折间标准差是均值的 46%，
       用 28 个样本给模型排名在统计上等于抛硬币
       （实测同一模型 MAPE 变异系数 50%~65%）。

    因此改为默认 8 折、min_train=150，并输出配对 t 统计量：
    只有 edge_t_stat 显著为正，才认为模型真的比随机漫步强。
    """
    ordered = sorted(records, key=lambda record: record.date)
    n = len(ordered)

    # holdout 不能超过样本的 1/8，避免短序列上评估窗口吃掉全部数据。
    effective_holdout = min(holdout, max(3, n // 8))
    effective_folds = folds

    # 重模型每次拟合代价高，折数减半，但保证至少 3 折。
    if model_cls.__name__ in HEAVY_MODEL_NAMES:
        effective_folds = max(3, folds // 2)

    fold_pairs = build_folds(
        ordered,
        horizon=effective_holdout,
        folds=effective_folds,
        min_train=max(min_train, effective_holdout + 45),
    )

    fold_rows: list[dict[str, float]] = []
    for train, test in fold_pairs:
        if len(test) < 3:
            continue
        try:
            model = model_cls().fit(train)
            predictions = model.predict(len(test))
        except Exception:
            continue
        if not predictions or any(value <= 0 for value in predictions):
            continue

        actual = [record.price for record in test]
        anchor = train[-1].price
        if residual_sink is not None:
            sigma_fold = model.recent_volatility() if hasattr(model, "recent_volatility") else 0.02
            for step, (pred_p, rec_t) in enumerate(zip(predictions, test), start=1):
                if pred_p > 0 and rec_t.price > 0:
                    residual_sink.append((float(pred_p), float(rec_t.price), step, float(sigma_fold)))
        # 基准必须是「随机漫步平坦预测」。
        # 早期用「逐日滞后真实价」做基准，它会追噪声，比平坦预测更差，
        # 结果连 naive 都被算出正技能分，排序被污染。
        random_walk = [anchor] * len(test)

        fold_rows.append(
            {
                "mae": mae(actual, predictions),
                "rmse": rmse(actual, predictions),
                "mape": mape(actual, predictions),
                "smape": smape(actual, predictions),
                "mase": mase(actual, predictions, random_walk),
                # 多步路径必须用逐步方向，否则 naive 平线会被算成高命中率
                #（历史实测曾出现 82% 这种不可能的数字）。
                "directional_accuracy": path_directional_accuracy(actual, predictions),
                "direction_coverage": hit_rate_coverage(actual, predictions),
                "baseline_mape": mape(actual, random_walk),
                "win": 1.0 if mape(actual, predictions) < mape(actual, random_walk) else 0.0,
                "count": float(len(test)),
            }
        )

    if not fold_rows:
        # 多折全部失败时退化到滚动单步；仍失败才判为无效。
        result = walk_forward_backtest(
            ordered, model_cls, min_train=max(60, n // 2), max_steps=3
        )
        if result.get("valid"):
            result["folds"] = 1.0
        return result

    def _mean_of(key: str) -> float:
        return sum(row[key] for row in fold_rows) / len(fold_rows)

    # 配对差分：逐折比较「基准误差 - 模型误差」，正值表示模型更好。
    diffs = [row["baseline_mape"] - row["mape"] for row in fold_rows]
    t_stat, diff_std = _paired_significance(diffs)
    df = max(1, len(fold_rows) - 1)
    p_value = one_sided_p_value(t_stat, df=df) if len(fold_rows) >= 2 else 1.0

    result = {
        "mae": round(_mean_of("mae"), 4),
        "rmse": round(_mean_of("rmse"), 4),
        "mape": round(_mean_of("mape"), 4),
        "smape": round(_mean_of("smape"), 4),
        "mase": round(_mean_of("mase"), 4),
        "win_rate": round(_mean_of("win"), 4),
        "directional_accuracy": round(_mean_of("directional_accuracy"), 4),
        "direction_coverage": round(_mean_of("direction_coverage"), 4),
        "baseline_mape": round(_mean_of("baseline_mape"), 4),
        "sample_count": float(sum(row["count"] for row in fold_rows)),
        "folds": float(len(fold_rows)),
        "valid": 1.0,
        # 配对检验结果：t 越大、p 越小，越可以相信「领先」不是折的运气。
        "edge_t_stat": round(t_stat, 3),
        "edge_p_value": round(p_value, 4),
        "edge_std": round(diff_std, 5),
        "edge_mean": round(mean(diffs), 5),
    }
    baseline = result["baseline_mape"]
    result["mape_improvement"] = round(
        (baseline - result["mape"]) / baseline if baseline else 0.0, 4
    )
    result["skill_score"] = round(1.0 - result["mape"] / baseline if baseline else 0.0, 4)
    return result


def is_reliable(metrics: dict[str, float]) -> bool:
    """指标是否可用于决策：回测确实跑过、样本量足够、折数足够。

    折数门槛是这次新加的：只有 1~2 折时无法估计折间波动，
    也就无法判断「领先随机漫步」是真本事还是运气。
    """
    if not metrics.get("valid"):
        return False
    if metrics.get("sample_count", 0) < MIN_TRUSTED_SAMPLES:
        return False
    if metrics.get("folds", 0) < MIN_TRUSTED_FOLDS:
        return False
    return True


def beats_baseline(metrics: dict[str, float], min_edge: float = 0.01, min_t: float = 2.0) -> bool:
    """是否显著优于随机漫步。

    「回测有效」和「真有预测力」是两件完全不同的事：
    一个模型可以回测得很规矩，却完全打不赢随机漫步（例如 naive 自己）。
    实盘只能采用后者，否则就是在为噪声付费。

    现在额外要求配对 t 统计量显著（默认 t>2.0，约对应 95% 置信），
    而不是只看平均 edge——平均 edge 很容易被一两折的极端值撑起来。
    """
    if not is_reliable(metrics):
        return False
    baseline = metrics.get("baseline_mape", 0.0)
    mape_value = metrics.get("mape", 0.0)
    if baseline <= 0:
        return False
    edge = (baseline - mape_value) / baseline
    if edge < min_edge:
        return False
    # t 为 0 说明是退化路径（单折），此时无法证明优势，按不成立处理。
    if metrics.get("edge_t_stat", 0.0) < min_t:
        return False
    q_value = metrics.get("fdr_q_value")
    if q_value is not None and float(q_value) > 0.10:
        return False
    return True


def apply_fdr_adjustment(outputs: list[dict[str, object]]) -> list[dict[str, object]]:
    """对同一轮评估中的所有模型执行 Benjamini-Hochberg FDR 多重检验校正。

    就地给每个可靠模型的 ``metrics`` 写入 ``fdr_q_value``，防止「从 20 个模型里
    硬挑一个 p<0.05」带来的假阳性。
    """
    reliable_indices: list[int] = []
    p_values: list[float] = []
    for idx, row in enumerate(outputs):
        metrics = row.get("metrics")
        if isinstance(metrics, dict) and is_reliable(metrics):
            reliable_indices.append(idx)
            p_values.append(float(metrics.get("edge_p_value", 1.0)))

    q_values = benjamini_hochberg_fdr(p_values)
    for idx, q in zip(reliable_indices, q_values):
        metrics = outputs[idx]["metrics"]
        if isinstance(metrics, dict):
            metrics["fdr_q_value"] = round(q, 4)

    for idx, row in enumerate(outputs):
        metrics = row.get("metrics")
        if isinstance(metrics, dict) and "fdr_q_value" not in metrics:
            metrics["fdr_q_value"] = 1.0
    return outputs


def ranking_key(metrics: dict[str, float]) -> tuple[int, float, float, str]:
    """统一排序键：不可靠的模型一律沉底。

    顺序：有效性 → MAPE 升序 → 方向命中率降序。
    不可靠模型给一个极大的 MAPE，确保永远不会被选成 best_model。
    """
    if not is_reliable(metrics):
        return (1, 10**6, 0.0, "")
    return (
        0,
        metrics.get("mape", 10**6),
        -metrics.get("directional_accuracy", 0.0),
        "",
    )
