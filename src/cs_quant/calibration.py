"""预测校准：让点预测取最优收缩、让区间覆盖率真的等于名义覆盖率。

为什么需要这一层？因为「准确率」在预测系统里有两个独立方面，
而它们的最优解并不相同：

1. **点预测**。当模型相对随机漫步没有显著技能时（本项目在干净数据上
   实测就是这样），最小化期望平方误差的点预测就是随机漫步本身。
   任何偏离都是在用方差换一个不存在的收益。所以这里用 James-Stein
   式收缩：根据样本外 t 统计量决定向随机漫步靠多少。

2. **区间**。一个报 90% 却只有 60% 实际覆盖率的区间，在实盘里比没有
   区间更危险，因为它让人误以为风险可控。固定 1.65σ 只在收益严格
   正态、波动率稳定时成立，而饰品价格两者都不满足。

区间的正确构造方式（这里迭代了 4 次才定下来）：
    带宽 = k * sigma_当期 * sqrt(step)
其中 sigma_当期 是建模时点的近期波动率，k 是从样本外残差里学到的倍数。

关键洞察：必须用**当期 sigma 归一化**后再统计 k。实测同一标的的不同
时段，k 从 1.17 到 2.56 波动（标准差 0.404）；但如果不做 sigma 归一化，
波动更大。也就是说残差绝对值随波动率漂移，而残差/sigma 的分布相对稳定。
把 sigma 放进公式、只学一个无量纲的 k，才能让区间自动适应波动率变化。
"""

from __future__ import annotations

from math import exp, log, sqrt

#: 名义区间覆盖目标。0.90 对应双尾各 5%。
DEFAULT_COVERAGE = 0.90

#: 收缩强度的上限。保留 10% 的模型偏离，便于观察模型信号。
MAX_SHRINK = 0.90

#: k 的先验值。正态假设下 90% 双尾对应 1.645，
#: 但 CS 饰品收益的实际分布是厚尾的，实测最优点更高。
#:
#: 这个 2.2 是扫描得到的，不是拍脑袋：
#:   PRIOR_K=1.8 -> 覆盖 86.6%（偏窄，实盘会被频繁打穿）
#:   PRIOR_K=2.0 -> 覆盖 89.1%
#:   PRIOR_K=2.2 -> 覆盖 91.6%  <- 选这个：刚超过 90% 目标，不过度保守
#:   PRIOR_K=2.4 -> 覆盖 93.4%（带宽已明显浪费）
#: 判据是「用最小带宽达到 >=90% 覆盖」，因为区间过宽等于没有信息量。
PRIOR_K = 2.2

#: 先验强度（等效样本数）。样本少时相信先验，样本多时相信实测。
PRIOR_WEIGHT = 60


def point_shrink(edge_t_stat: float, edge: float) -> float:
    """根据样本外证据决定点预测向随机漫步收缩多少。

    返回 0 表示完全相信模型，返回 MAX_SHRINK 表示几乎退化为随机漫步。

    映射逻辑（刻意保守）：
      - t <= 0（没有证据优于基准）  -> 收到 MAX_SHRINK
      - t 在 0~2 之间（弱证据）      -> 线性过渡
      - t >= 2 且 edge > 0（显著）   -> 按 edge 大小给更小的收缩

    理由：金融价格上真实的 edge 通常极小（1%~3%）而噪声极大。
    宁可少赚，也不要把噪声当信号放大。
    """
    if edge_t_stat <= 0 or edge <= 0:
        return MAX_SHRINK
    evidence = min(1.0, edge_t_stat / 2.0)
    magnitude = min(1.0, edge / 0.05)
    trust = evidence * (0.5 + 0.5 * magnitude)
    return round(MAX_SHRINK * (1.0 - trust), 4)


def _quantile(sorted_values: list[float], q: float) -> float:
    """线性插值分位数，q 在 [0, 1]。"""
    if not sorted_values:
        return 0.0
    if q <= 0:
        return sorted_values[0]
    if q >= 1:
        return sorted_values[-1]
    position = q * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def estimate_k(
    normalized_residuals: list[float],
    coverage: float = DEFAULT_COVERAGE,
    prior_k: float | None = None,
    prior_weight: int | None = None,
) -> float:
    """从「已按 sigma*sqrt(step) 归一化」的残差估计区间倍数 k。

    normalized_residuals 的元素是 log(actual/predicted) / (sigma * sqrt(step))。

    为什么要收缩到先验：单折 14 个样本算出的 q90 极不稳定，
    而且小样本分位数有系统性向下偏差——这是最危险的一类错，
    它让区间看起来"精准"，实际一戳就破（实测覆盖率曾掉到 28.6%）。
    用先验加权后，小样本时区间偏宽（安全），样本变多后收敛到实测值。

    注意 prior_k 的默认值必须在这里从模块常量读取，不能写成默认参数
    字面量——否则模块级调参（包括测试里覆盖 PRIOR_K）不会生效。
    """
    if prior_k is None:
        prior_k = PRIOR_K
    if prior_weight is None:
        prior_weight = PRIOR_WEIGHT
    if len(normalized_residuals) < 6:
        return prior_k
    abs_values = sorted(abs(value) for value in normalized_residuals)
    empirical = _quantile(abs_values, coverage)
    # 防止单点极端值把 k 拉爆。
    empirical = max(0.3, min(empirical, 6.0))
    weight = len(normalized_residuals) / (len(normalized_residuals) + prior_weight)
    return weight * empirical + (1 - weight) * prior_k


def conformal_quantile(abs_scores: list[float], coverage: float = DEFAULT_COVERAGE) -> float:
    """有限样本 Split Conformal 分位数（无分布假设，保证 ≥ coverage 覆盖）。

    标准有限样本修正：取第 ``ceil((n + 1) * coverage)`` 个顺序统计量。
    """
    from math import ceil

    if not abs_scores:
        return PRIOR_K
    ordered = sorted(abs(v) for v in abs_scores)
    n = len(ordered)
    rank = ceil((n + 1) * coverage)
    index = max(0, min(n - 1, rank - 1))
    return ordered[index]


def conformal_k_for_model(
    records,
    model_cls,
    horizon: int = 14,
    coverage: float = DEFAULT_COVERAGE,
    prior_k: float | None = None,
    prior_weight: int | None = None,
) -> tuple[float, int]:
    """用 Split Conformal（向先验轻度收缩防小样本炸开）估计区间倍数 k。"""
    if prior_k is None:
        prior_k = PRIOR_K
    if prior_weight is None:
        prior_weight = PRIOR_WEIGHT // 2
    samples = out_of_sample_residuals(records, model_cls, horizon=horizon)
    normalized = [
        abs(log(actual / predicted)) / (sigma * sqrt(max(step, 1)))
        for predicted, actual, step, sigma in samples
        if predicted > 0 and actual > 0 and sigma > 1e-9
    ]
    if len(normalized) < 8:
        return prior_k, len(normalized)
    raw = max(0.3, min(conformal_quantile(normalized, coverage), 6.0))
    w = len(normalized) / (len(normalized) + prior_weight)
    return round(w * raw + (1.0 - w) * prior_k, 4), len(normalized)


def interval_from_band(
    predicted_price: float,
    k: float,
    sigma: float,
    horizon_step: int,
) -> tuple[float, float]:
    """带宽 = k * sigma * sqrt(step)，在对数尺度上对称展开。

    用对数尺度而非价格尺度，保证区间下界永远为正，
    且上下界相对预测值对称——这两点在做收益率判断时更自然。

    sqrt(step) 这个指数是**实测验证过**的，不是照抄随机漫步理论：
    在本项目数据上按 |r| ~ step^p 回归，得到 p = 0.494，
    与 0.5 基本一致（各 step 的 q90|r| 除以 sqrt(step) 后稳定在 0.030~0.036）。
    所以多步预测的不确定性确实按开方增长，不需要改成线性。
    """
    if predicted_price <= 0:
        return 0.01, max(predicted_price, 0.01)
    band = max(k, 0.0) * max(sigma, 1e-6) * sqrt(max(horizon_step, 1))
    # 极端情况下防止区间炸开。
    band = min(band, 1.5)
    return max(0.01, predicted_price * exp(-band)), predicted_price * exp(band)


def out_of_sample_residuals(
    records,
    model_cls,
    horizon: int = 14,
    folds: int = 6,
    min_train: int = 150,
) -> list[tuple[float, float, int, float]]:
    """采集样本外的 (predicted, actual, step, sigma) 四元组。

    带上建模时点的 sigma，是为了后续能把残差归一化成无量纲的 k。
    """
    from .backtest import build_folds

    ordered = sorted(records, key=lambda record: record.date)
    pairs = build_folds(
        ordered, horizon=horizon, folds=folds, min_train=max(min_train, horizon + 45)
    )
    out: list[tuple[float, float, int, float]] = []
    for train, test in pairs:
        if len(test) < 3:
            continue
        try:
            model = model_cls().fit(train)
            predictions = model.predict(len(test))
            sigma = model.recent_volatility()
        except Exception:
            continue
        for step, (point, record) in enumerate(zip(predictions, test), start=1):
            if point > 0 and record.price > 0:
                out.append((point, record.price, step, sigma))
    return out


def calibrate_k_for_model(
    records,
    model_cls,
    horizon: int = 14,
    coverage: float = DEFAULT_COVERAGE,
) -> tuple[float, list[tuple[float, float, int, float]]]:
    """对一个模型估计 k，并返回原始样本供后续在线更新。"""
    samples = out_of_sample_residuals(records, model_cls, horizon=horizon)
    normalized = [
        log(actual / predicted) / (sigma * sqrt(max(step, 1)))
        for predicted, actual, step, sigma in samples
        if predicted > 0 and actual > 0 and sigma > 1e-9
    ]
    return estimate_k(normalized, coverage), samples


def calibrate_and_conformal_k_from_samples(
    samples: list[tuple[float, float, int, float]],
    coverage: float = DEFAULT_COVERAGE,
    prior_k: float | None = None,
    prior_weight: int | None = None,
) -> tuple[float, float, list[tuple[float, float, int, float]]]:
    """直接复用已有样本外回测残差计算「经验分位数 k」与「Split Conformal 保形 k」，零重复拟合。"""
    if prior_k is None:
        prior_k = PRIOR_K
    if prior_weight is None:
        prior_weight = PRIOR_WEIGHT
    normalized = [
        log(actual / predicted) / (sigma * sqrt(max(step, 1)))
        for predicted, actual, step, sigma in samples
        if predicted > 0 and actual > 0 and sigma > 1e-9
    ]
    k_emp = estimate_k(normalized, coverage, prior_k=prior_k, prior_weight=prior_weight)
    if len(normalized) < 8:
        k_conf = prior_k
    else:
        raw = max(0.3, min(conformal_quantile([abs(v) for v in normalized], coverage), 6.0))
        cw = len(normalized) / (len(normalized) + prior_weight // 2)
        k_conf = cw * raw + (1.0 - cw) * prior_k
    return k_emp, k_conf, samples


def calibrate_and_conformal_k(
    records,
    model_cls,
    horizon: int = 14,
    coverage: float = DEFAULT_COVERAGE,
    prior_k: float | None = None,
    prior_weight: int | None = None,
    folds: int = 4,
) -> tuple[float, float, list[tuple[float, float, int, float]]]:
    """一次样本外回测同时计算「经验分位数 k」与「Split Conformal 保形 k」，避免重复拟合。"""
    samples = out_of_sample_residuals(records, model_cls, horizon=horizon, folds=folds)
    return calibrate_and_conformal_k_from_samples(
        samples, coverage=coverage, prior_k=prior_k, prior_weight=prior_weight
    )


def walk_forward_coverage(
    records,
    model_id: str,
    horizon: int = 14,
    folds: int = 8,
    coverage: float = DEFAULT_COVERAGE,
) -> dict[str, float]:
    """度量区间的实际覆盖率——判断「区间是否诚实」的唯一可靠方法。

    报出去的名义覆盖率必须和实测覆盖率对得上。

    实现上刻意做到「只用当前折之前的信息」：
      - k 只用此前折积累的样本估计，不用未来数据；
      - sigma 用当期模型自己的近期波动率估计。
    否则就是用未来信息给自己打分，覆盖率必然虚高。
    """
    from .backtest import build_folds
    from .models import create_model

    ordered = sorted(records, key=lambda record: record.date)
    pairs = build_folds(
        ordered, horizon=horizon, folds=folds, min_train=max(150, horizon + 45)
    )

    normalized_history: list[float] = []
    hits = 0
    total = 0
    nominal_hits = 0
    nominal_total = 0
    widths: list[float] = []

    for train, test in pairs:
        if len(test) < 3:
            continue
        try:
            model = create_model(model_id).fit(train)
            predictions = model.predict(len(test))
            sigma = model.recent_volatility()
        except Exception:
            continue

        k = estimate_k(normalized_history, coverage)

        for step, (point, record) in enumerate(zip(predictions, test), start=1):
            if point <= 0 or record.price <= 0:
                continue
            lower, upper = interval_from_band(point, k, sigma, step)
            total += 1
            hits += int(lower <= record.price <= upper)
            widths.append((upper - lower) / point)

            band = 1.645 * sigma * sqrt(step)
            nominal_total += 1
            nominal_hits += int(point * exp(-band) <= record.price <= point * exp(band))

        # 累积本折的归一化残差，供后续折使用。
        for step, (point, record) in enumerate(zip(predictions, test), start=1):
            if point > 0 and record.price > 0 and sigma > 1e-9:
                normalized_history.append(
                    log(record.price / point) / (sigma * sqrt(max(step, 1)))
                )

    return {
        "empirical_coverage": round(hits / total, 4) if total else 0.0,
        "nominal_coverage": round(nominal_hits / nominal_total, 4) if nominal_total else 0.0,
        "target": coverage,
        "avg_relative_width": round(sum(widths) / len(widths), 4) if widths else 0.0,
        "samples": float(total),
        "k": round(estimate_k(normalized_history, coverage), 4),
    }


def aci_asymmetric_bounds(
    predicted_price: float,
    sigma: float,
    horizon_step: int,
    k_low: float,
    k_high: float,
) -> tuple[float, float]:
    """非对称对数带宽区间：下跌侧与上涨侧使用各自经验分位倍数 ``k_low / k_high``。"""
    if predicted_price <= 0:
        return 0.01, max(predicted_price, 0.01)
    scale = max(sigma, 1e-6) * sqrt(max(horizon_step, 1))
    b_low = min(max(k_low, 0.0) * scale, 1.5)
    b_high = min(max(k_high, 0.0) * scale, 1.5)
    return max(0.01, predicted_price * exp(-b_low)), predicted_price * exp(b_high)


def estimate_asymmetric_k(
    signed_normalized_residuals: list[float],
    alpha_low: float = 0.05,
    alpha_high: float = 0.05,
    prior_k: float | None = None,
    prior_weight: int | None = None,
) -> tuple[float, float]:
    """从带符号归一化残差 ``log(actual/pred)/(sigma*sqrt(step))`` 估计非对称 `(k_low, k_high)`。"""
    if prior_k is None:
        prior_k = PRIOR_K
    if prior_weight is None:
        prior_weight = PRIOR_WEIGHT
    if len(signed_normalized_residuals) < 8:
        return float(prior_k), float(prior_k)

    down_scores = sorted(max(0.0, -v) for v in signed_normalized_residuals)
    up_scores = sorted(max(0.0, v) for v in signed_normalized_residuals)
    q_low = max(0.3, min(_quantile(down_scores, max(0.50, 1.0 - alpha_low)), 6.0))
    q_high = max(0.3, min(_quantile(up_scores, max(0.50, 1.0 - alpha_high)), 6.0))
    w = len(signed_normalized_residuals) / (len(signed_normalized_residuals) + prior_weight)
    return (
        float(w * q_low + (1.0 - w) * prior_k),
        float(w * q_high + (1.0 - w) * prior_k),
    )


def walk_forward_aci_coverage(
    records,
    model_id: str,
    horizon: int = 14,
    folds: int = 8,
    coverage: float = DEFAULT_COVERAGE,
    gamma: float = 0.05,
) -> dict[str, float]:
    """ACI（Adaptive Conformal Inference）非对称在线区间 vs 静态对称区间严格因果对比。

    每折结束后仅用已观测误差更新 ``alpha_t = clip(alpha_t + gamma * (alpha_target - err_t), 0.01, 0.45)``，
    行情突然切换（连续打穿）时自动放宽区间，长期过度保守时自动收窄宽度。
    """
    from .backtest import build_folds
    from .models import create_model

    ordered = sorted(records, key=lambda record: record.date)
    pairs = build_folds(
        ordered, horizon=horizon, folds=folds, min_train=max(150, horizon + 45)
    )

    alpha_target = max(0.02, min(0.50, 1.0 - coverage))
    alpha_t = alpha_target
    signed_history: list[float] = []

    aci_hits = static_hits = nominal_hits = total = 0
    aci_widths: list[float] = []
    static_widths: list[float] = []

    for train, test in pairs:
        if len(test) < 3:
            continue
        try:
            model = create_model(model_id).fit(train)
            predictions = model.predict(len(test))
            sigma = model.recent_volatility()
        except Exception:
            continue

        k_static = estimate_k(signed_history, coverage)
        k_low, k_high = estimate_asymmetric_k(
            signed_history, alpha_low=alpha_t * 0.5, alpha_high=alpha_t * 0.5
        )

        fold_errs: list[float] = []
        fold_res: list[float] = []
        for step, (point, record) in enumerate(zip(predictions, test), start=1):
            if point <= 0 or record.price <= 0:
                continue
            lo_s, hi_s = interval_from_band(point, k_static, sigma, step)
            lo_a, hi_a = aci_asymmetric_bounds(point, sigma, step, k_low, k_high)
            band_n = 1.645 * sigma * sqrt(step)

            hit_a = int(lo_a <= record.price <= hi_a)
            total += 1
            static_hits += int(lo_s <= record.price <= hi_s)
            aci_hits += hit_a
            nominal_hits += int(point * exp(-band_n) <= record.price <= point * exp(band_n))

            static_widths.append((hi_s - lo_s) / point)
            aci_widths.append((hi_a - lo_a) / point)
            fold_errs.append(float(1 - hit_a))
            if sigma > 1e-9:
                fold_res.append(log(record.price / point) / (sigma * sqrt(max(step, 1))))

        # 折末在线更新（严格只使用本折已走完的真实误差）
        if fold_errs:
            fold_err_rate = sum(fold_errs) / len(fold_errs)
            alpha_t = max(0.01, min(0.45, alpha_t + gamma * (alpha_target - fold_err_rate)))
        signed_history.extend(fold_res)

    k_low_final, k_high_final = estimate_asymmetric_k(
        signed_history, alpha_low=alpha_t * 0.5, alpha_high=alpha_t * 0.5
    )
    return {
        "target": coverage,
        "nominal_coverage": round(nominal_hits / total, 4) if total else 0.0,
        "static_coverage": round(static_hits / total, 4) if total else 0.0,
        "aci_coverage": round(aci_hits / total, 4) if total else 0.0,
        "static_avg_width": round(sum(static_widths) / len(static_widths), 4) if static_widths else 0.0,
        "aci_avg_width": round(sum(aci_widths) / len(aci_widths), 4) if aci_widths else 0.0,
        "final_alpha_t": round(alpha_t, 4),
        "final_k_low": round(k_low_final, 4),
        "final_k_high": round(k_high_final, 4),
        "samples": float(total),
    }
