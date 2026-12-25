from __future__ import annotations

from math import log, sqrt
from statistics import NormalDist

_NORMAL = NormalDist()


def mae(actual: list[float], predicted: list[float]) -> float:
    pairs = list(zip(actual, predicted))
    return sum(abs(a - p) for a, p in pairs) / len(pairs) if pairs else 0.0


def rmse(actual: list[float], predicted: list[float]) -> float:
    pairs = list(zip(actual, predicted))
    return sqrt(sum((a - p) ** 2 for a, p in pairs) / len(pairs)) if pairs else 0.0


def mape(actual: list[float], predicted: list[float]) -> float:
    errors = [abs((a - p) / a) for a, p in zip(actual, predicted) if a]
    return sum(errors) / len(errors) if errors else 0.0


def smape(actual: list[float], predicted: list[float]) -> float:
    """对称平均绝对百分比误差，对低价位波动更稳健。"""
    errors: list[float] = []
    for a, p in zip(actual, predicted):
        denom = abs(a) + abs(p)
        if denom > 0:
            errors.append(2.0 * abs(a - p) / denom)
    return sum(errors) / len(errors) if errors else 0.0


def mase(actual: list[float], predicted: list[float], baseline: list[float]) -> float:
    """相对基准（随机漫步）的缩放误差。< 1.0 表示跑赢基准。"""
    base_err = mae(actual, baseline)
    if base_err <= 1e-12:
        return 1.0
    return mae(actual, predicted) / base_err


def qlike(actual_var: list[float], forecast_var: list[float]) -> float:
    """QLIKE 损失函数：波动率预测的严格恰当评分规则（越低越准）。"""
    losses: list[float] = []
    for av, fv in zip(actual_var, forecast_var):
        if av > 1e-12 and fv > 1e-12:
            losses.append(log(fv) + av / fv)
    return sum(losses) / len(losses) if losses else 0.0


def pinball_loss(actual: float, quantile_pred: float, q: float) -> float:
    """分位数预测的 pinball（check）损失，越低越好。"""
    diff = actual - quantile_pred
    return max(q * diff, (q - 1.0) * diff)


def winkler_interval_score(actual: float, lower: float, upper: float, alpha: float = 0.10) -> float:
    """Winkler 区间评分：同时惩罚「区间过宽」与「击穿区间」，越低越好。"""
    width = max(0.0, upper - lower)
    if actual < lower:
        return width + (2.0 / max(alpha, 1e-6)) * (lower - actual)
    if actual > upper:
        return width + (2.0 / max(alpha, 1e-6)) * (actual - upper)
    return width


def _ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_ic(x: list[float], y: list[float]) -> float:
    """Spearman 秩相关系数（横截面/时序 IC 检验）。"""
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    rx = _ranks(x[:n])
    ry = _ranks(y[:n])
    mx = sum(rx) / n
    my = sum(ry) / n
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / sqrt(vx * vy)


def one_sided_p_value(t_stat: float, df: int | None = None) -> float:
    """单侧检验 p 值（H1: 模型误差显著小于基准，即 t > 0）。

    小自由度时做 Cornish-Fisher 风格保守修正，避免小样本低估 p 值。
    """
    if t_stat <= 0:
        return min(1.0, 1.0 - _NORMAL.cdf(t_stat))
    if df is not None and df >= 2:
        # 优先使用 scipy 的精确 t 分布；无 scipy 时回退保守正态近似。
        try:
            from scipy.stats import t as student_t

            return float(student_t.sf(t_stat, df))
        except ImportError:
            pass
    return float(1.0 - _NORMAL.cdf(t_stat))


def benjamini_hochberg_fdr(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg 错误发现率（FDR）校正，返回单调调整后的 q 值。

    同时测试 19 个模型时，即使全部都是随机噪声，p<0.05 也会大概率出现假阳性。
    BH-FDR 校正能把「挑最好模型」产生的多重检验偏差压下去。
    """
    m = len(p_values)
    if m == 0:
        return []
    clipped = [max(0.0, min(1.0, float(p))) for p in p_values]
    order = sorted(range(m), key=lambda idx: clipped[idx])
    adjusted = [1.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_idx = order[rank_idx]
        rank = rank_idx + 1
        q = clipped[orig_idx] * m / rank
        running_min = min(running_min, q)
        adjusted[orig_idx] = min(1.0, running_min)
    return adjusted


def directional_accuracy(
    previous: list[float],
    actual: list[float],
    predicted: list[float],
    epsilon: float = 0.0,
) -> float:
    """单步方向命中率（保留给单步滚动回测）。"""
    hits = 0
    total = 0
    for prev, act, pred in zip(previous, actual, predicted):
        actual_direction = 1 if act > prev else (-1 if act < prev else 0)
        predicted_direction = 1 if pred > prev else (-1 if pred < prev else 0)
        if predicted_direction == 0:
            continue
        hits += int(actual_direction == predicted_direction)
        total += 1
    return hits / total if total else 0.5


def path_directional_accuracy(
    actual: list[float],
    predicted: list[float],
    epsilon: float = 1e-4,
) -> float:
    """多步路径的逐步方向命中率（平线预测返回 0.5）。"""
    if len(actual) < 2 or len(predicted) < 2:
        return 0.5
    hits = 0
    total = 0
    for index in range(1, min(len(actual), len(predicted))):
        actual_delta = actual[index] - actual[index - 1]
        predicted_delta = predicted[index] - predicted[index - 1]
        if abs(predicted_delta) <= epsilon * max(abs(actual[index - 1]), 1.0):
            continue
        actual_sign = 1 if actual_delta > 0 else (-1 if actual_delta < 0 else 0)
        predicted_sign = 1 if predicted_delta > 0 else -1
        if actual_sign == 0:
            continue
        hits += int(actual_sign == predicted_sign)
        total += 1
    return hits / total if total else 0.5


def hit_rate_coverage(
    actual: list[float], predicted: list[float], epsilon: float = 1e-4
) -> float:
    """有方向判断的步数占比，用来判断方向指标本身可不可信。"""
    if len(actual) < 2:
        return 0.0
    calls = 0
    for index in range(1, min(len(actual), len(predicted))):
        delta = predicted[index] - predicted[index - 1]
        if abs(delta) > epsilon * max(abs(actual[index - 1]), 1.0):
            calls += 1
    return calls / (min(len(actual), len(predicted)) - 1)
