"""回测统计稳健性工具：PSR / DSR / 移动块自助法 / 最小 Track Record 长度。

顶级量化系统不会只看一个年化 Sharpe 就宣布策略有效：短样本、偏度、厚尾、
多参数试错都会让 Sharpe 显著高估。本模块提供四种互补检验：

  - **PSR**（Probabilistic Sharpe Ratio, Bailey & López de Prado 2012）：
    在给定观测数、偏度、峰度下，真实 Sharpe 大于基准（默认 0）的概率；
  - **DSR**（Deflated Sharpe Ratio, 2014）：把「试了多少组参数」的期望最大
    Sharpe 作为门槛，惩罚多重检验/过拟合；
  - **移动块自助法**（moving block bootstrap）：保留收益序列的自相关结构，
    给出年化 Sharpe 的 95% 置信区间；
  - **MinTRL**：达到目标置信度所至少需要的样本长度，回答「还要跑多久才能相信」。

所有函数只接受「每期收益序列」（本项目为日收益），年化只在输出/基准换算时做。
"""

from __future__ import annotations

import math
import random
from math import sqrt
from statistics import NormalDist
from typing import Any, Sequence

_N = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def _clean(returns: Sequence[float]) -> list[float]:
    out: list[float] = []
    for r in returns:
        try:
            v = float(r)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            out.append(v)
    return out


def _moments(returns: list[float]) -> tuple[float, float, float, float]:
    """返回 (均值, 标准差, 偏度, 峰度[正态=3])；样本不足时返回 0。"""
    n = len(returns)
    if n == 0:
        return 0.0, 0.0, 0.0, 3.0
    mu = sum(returns) / n
    var = sum((r - mu) ** 2 for r in returns) / n
    if var <= 1e-24:
        return mu, 0.0, 0.0, 3.0
    sd = sqrt(var)
    m3 = sum((r - mu) ** 3 for r in returns) / n
    m4 = sum((r - mu) ** 4 for r in returns) / n
    return mu, sd, m3 / (sd ** 3), m4 / (var * var)


def per_period_sharpe(returns: Sequence[float]) -> float:
    rs = _clean(returns)
    if len(rs) < 2:
        return 0.0
    mu, sd, _, _ = _moments(rs)
    return mu / sd if sd > 1e-12 else 0.0


def annualized_sharpe(returns: Sequence[float], *, periods_per_year: float = 365.0) -> float:
    return per_period_sharpe(returns) * sqrt(float(periods_per_year))


def probabilistic_sharpe_ratio(
    returns: Sequence[float],
    *,
    benchmark_sr: float = 0.0,
    periods_per_year: float = 365.0,
) -> float | None:
    """PSR：真实年化 Sharpe 大于 ``benchmark_sr``（年化）的概率。

    样本 < 3 或收益无波动时返回 ``None``（无法判断，绝不返回 1 伪装确定）。
    """
    rs = _clean(returns)
    n = len(rs)
    if n < 3:
        return None
    mu, sd, skew, kurt = _moments(rs)
    if sd <= 1e-12:
        return None
    sr = mu / sd  # 每期
    sr_star = float(benchmark_sr) / sqrt(float(periods_per_year))
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom_sq <= 1e-12:
        return None
    z = (sr - sr_star) * sqrt(n - 1.0) / sqrt(denom_sq)
    return float(max(0.0, min(1.0, _N.cdf(z))))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """N 次独立试验下「纯噪声」期望最大 Sharpe（每期单位，Bailey & López de Prado）。"""
    n = int(n_trials)
    if n <= 1:
        return 0.0
    if sr_std <= 0:
        return 0.0
    inv1 = _N.inv_cdf(1.0 - 1.0 / n)
    inv2 = _N.inv_cdf(1.0 - 1.0 / (n * math.e))
    return float(sr_std * ((1.0 - _EULER_GAMMA) * inv1 + _EULER_GAMMA * inv2))


def deflated_sharpe_ratio(
    returns: Sequence[float],
    *,
    n_trials: int = 1,
    periods_per_year: float = 365.0,
    sr_std: float | None = None,
) -> float | None:
    """DSR：扣除「试了 n_trials 组参数」带来的选择偏差后，Sharpe > 0 的概率。

    ``sr_std`` 是各次试验每期 Sharpe 的标准差；缺省用零假设下 SR 的标准误
    ``1/sqrt(n-1)`` 作为保守代理（无法拿到全部试验记录时的常用近似）。
    """
    rs = _clean(returns)
    n = len(rs)
    if n < 3:
        return None
    if n_trials <= 1:
        return probabilistic_sharpe_ratio(rs, benchmark_sr=0.0, periods_per_year=periods_per_year)
    std = float(sr_std) if sr_std is not None and sr_std > 0 else 1.0 / sqrt(max(n - 1, 1))
    sr0 = expected_max_sharpe(n_trials, std)
    mu, sd, skew, kurt = _moments(rs)
    if sd <= 1e-12:
        return None
    sr = mu / sd
    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom_sq <= 1e-12:
        return None
    z = (sr - sr0) * sqrt(n - 1.0) / sqrt(denom_sq)
    return float(max(0.0, min(1.0, _N.cdf(z))))


def block_bootstrap_sharpe_ci(
    returns: Sequence[float],
    *,
    n_boot: int = 500,
    block_size: int | None = None,
    periods_per_year: float = 365.0,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float | None, float | None]:
    """移动块自助法给出年化 Sharpe 的 ``1-alpha`` 置信区间（下界, 上界）。"""
    rs = _clean(returns)
    n = len(rs)
    if n < 10:
        return None, None
    block = int(block_size) if block_size else max(2, int(round(n ** (1.0 / 3.0))))
    block = max(1, min(n, block))
    rng = random.Random(int(seed))
    n_blocks = int(math.ceil(n / block))
    max_start = max(0, n - block)
    samples: list[float] = []
    sqrt_pp = sqrt(float(periods_per_year))
    for _ in range(max(1, int(n_boot))):
        boot: list[float] = []
        for _ in range(n_blocks):
            start = rng.randint(0, max_start) if max_start > 0 else 0
            boot.extend(rs[start : start + block])
        boot = boot[:n]
        mu, sd, _, _ = _moments(boot)
        if sd > 1e-12:
            samples.append((mu / sd) * sqrt_pp)
    if not samples:
        return None, None
    samples.sort()
    lo_idx = max(0, min(len(samples) - 1, int((alpha / 2.0) * len(samples))))
    hi_idx = max(0, min(len(samples) - 1, int((1.0 - alpha / 2.0) * len(samples)) - 1))
    return round(samples[lo_idx], 3), round(samples[hi_idx], 3)


def min_track_record_length(
    returns: Sequence[float],
    *,
    target_sr: float = 0.0,
    conf: float = 0.95,
    periods_per_year: float = 365.0,
) -> int | None:
    """达到 ``conf`` 置信度（真实年化 Sharpe > target_sr）至少需要的样本天数。"""
    rs = _clean(returns)
    n = len(rs)
    if n < 3:
        return None
    mu, sd, skew, kurt = _moments(rs)
    if sd <= 1e-12:
        return None
    sr = mu / sd
    target_per = float(target_sr) / sqrt(float(periods_per_year))
    if sr <= target_per + 1e-12:
        return None
    z = _N.inv_cdf(max(0.5, min(0.9999, float(conf))))
    factor = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if factor <= 0:
        return None
    n_star = 1.0 + factor * (z / (sr - target_per)) ** 2
    return int(math.ceil(n_star))


def sharpe_significance_summary(
    returns: Sequence[float],
    *,
    n_trials: int = 1,
    periods_per_year: float = 365.0,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """把上述检验打包成可直接写入回测摘要的字段（样本不足时值为 ``None``）。"""
    rs = _clean(returns)
    psr = probabilistic_sharpe_ratio(rs, periods_per_year=periods_per_year)
    dsr = deflated_sharpe_ratio(
        rs, n_trials=max(1, int(n_trials)), periods_per_year=periods_per_year
    )
    ci_low, ci_high = block_bootstrap_sharpe_ci(
        rs, n_boot=n_boot, periods_per_year=periods_per_year, seed=seed
    )
    mu, sd, skew, kurt = _moments(rs)
    return {
        "sharpe": round(annualized_sharpe(rs, periods_per_year=periods_per_year), 3),
        "sharpe_psr": round(psr, 4) if psr is not None else None,
        "sharpe_dsr": round(dsr, 4) if dsr is not None else None,
        "dsr_trials": max(1, int(n_trials)),
        "sharpe_ci_low": ci_low,
        "sharpe_ci_high": ci_high,
        "min_track_record_days": min_track_record_length(
            rs, target_sr=0.0, conf=0.95, periods_per_year=periods_per_year
        ),
        "return_skew": round(skew, 3) if len(rs) >= 3 and sd > 1e-12 else None,
        "return_kurtosis": round(kurt, 3) if len(rs) >= 3 and sd > 1e-12 else None,
        "n_obs": len(rs),
    }
