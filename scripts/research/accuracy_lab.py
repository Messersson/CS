"""准确率优化实验台：用大样本 × 多折，实测每个候选改进是否真的降低误差。

为什么要单独写这个脚本，而不是直接改代码？
因为「提高准确率」这件事最容易被自欺：改完看单个标的的单折结果变好，
就以为改进了。但实测过随机漫步 MAPE 的折间标准差是均值的 46%——
用一两个折做判断，任何改动都会"看起来有效"。

这里的判据：
  1. 每个方案必须在 items × folds 的大样本上评估；
  2. 必须与同折的随机漫步基准配对比较（paired），消除折难度差异；
  3. 报告配对 t 统计量，只有显著为正才认为改进成立。
"""

from __future__ import annotations

import argparse
import sys
from math import log, sqrt
from pathlib import Path
from statistics import mean, median, pstdev

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.config import DEFAULT_DATA_FILE
from cs_quant.data import group_by_item, load_market_data
from cs_quant.metrics import mape


def _log_returns(prices: list[float], window: int | None = None) -> list[float]:
    seq = prices[-window:] if window else prices
    return [
        log(seq[i] / seq[i - 1])
        for i in range(1, len(seq))
        if seq[i] > 0 and seq[i - 1] > 0
    ]


# ---------------------------------------------------------------------------
# 候选方案：每个函数接收训练集价格，返回 horizon 步预测路径
# ---------------------------------------------------------------------------


def f_random_walk(train: list[float], horizon: int) -> list[float]:
    """基准：平坦外推。这是任何方案的对照线。"""
    return [train[-1]] * horizon


def f_robust_anchor(train: list[float], horizon: int, k: int = 3) -> list[float]:
    """用近 k 日中位数做锚点，而不是最后收盘价。

    动机：最后一日价格含报价噪声（买价/卖价跳动），
    直接拿它做锚点等于把噪声一次性注入整条预测路径。
    中位数对跳点更稳健，能降低起点估计方差。
    """
    anchor = median(train[-k:])
    return [anchor] * horizon


def f_drift(train: list[float], horizon: int, window: int = 30, shrink: float = 0.5) -> list[float]:
    """带漂移的随机漫步，漂移按窗口均值并做收缩。"""
    rets = _log_returns(train, window)
    mu = mean(rets) if rets else 0.0
    mu *= shrink
    return [train[-1] * pow(2.718281828459045, mu * step) for step in range(1, horizon + 1)]


def f_ar1(train: list[float], horizon: int) -> list[float]:
    """AR(1) on log returns，均值回归/动量都用它。"""
    rets = _log_returns(train)
    if len(rets) < 20:
        return [train[-1]] * horizon
    x, y = rets[:-1], rets[1:]
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    phi = sxy / sxx if sxx > 1e-12 else 0.0
    phi = max(-0.9, min(0.9, phi))
    intercept = my - phi * mx
    # t 检验：不显著就退回随机漫步，避免在真随机序列上硬拟合
    resid = [b - (intercept + phi * a) for a, b in zip(x, y)]
    rv = sum(r * r for r in resid) / max(1, len(resid) - 2)
    se = sqrt(rv / sxx) if sxx > 1e-12 else float("inf")
    if not se or se == float("inf") or abs(phi / se) < 1.96:
        return [train[-1]] * horizon

    path: list[float] = []
    cur = rets[-1]
    cum = 0.0
    for _ in range(horizon):
        cur = intercept + phi * cur
        cum += cur
        path.append(train[-1] * pow(2.718281828459045, cum))
    return path


def f_ma(train: list[float], horizon: int, window: int = 10) -> list[float]:
    """移动平均外推。"""
    level = mean(train[-window:])
    return [level] * horizon


def f_damped_trend(train: list[float], horizon: int, window: int = 20, decay: float = 0.92) -> list[float]:
    """阻尼趋势：估计近期斜率，按几何衰减外推。"""
    if len(train) < window + 1:
        return [train[-1]] * horizon
    recent = train[-window:]
    slope = (recent[-1] - recent[0]) / max(len(recent) - 1, 1)
    path: list[float] = []
    cum = 0.0
    for _ in range(horizon):
        cum += slope * decay
        path.append(train[-1] + cum)
        slope *= decay
    return path


def f_holt(train: list[float], horizon: int, alpha: float = 0.25, beta: float = 0.08) -> list[float]:
    """Holt 线性趋势（阻尼）。"""
    level = train[0]
    trend = train[1] - train[0] if len(train) > 1 else 0.0
    for value in train[1:]:
        prev_level = level
        level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
    path: list[float] = []
    cum = 0.0
    for _ in range(horizon):
        cum += trend
        path.append(level + cum)
        trend *= 0.92
    return path


CANDIDATES = {
    "random_walk": f_random_walk,
    "robust_anchor3": lambda p, h: f_robust_anchor(p, h, 3),
    "robust_anchor5": lambda p, h: f_robust_anchor(p, h, 5),
    "drift30": lambda p, h: f_drift(p, h, 30, 0.5),
    "drift60": lambda p, h: f_drift(p, h, 60, 0.5),
    "ar1": f_ar1,
    "ma10": lambda p, h: f_ma(p, h, 10),
    "ma20": lambda p, h: f_ma(p, h, 20),
    "damped_trend": f_damped_trend,
    "holt": f_holt,
}


def build_folds(records, horizon: int, folds: int, min_train: int):
    """按时间顺序切出 (train_prices, actual_prices) 折。"""
    prices = [r.price for r in records]
    n = len(prices)
    if n < min_train + horizon:
        return []
    span = n - min_train - horizon
    step = max(1, span // max(1, folds - 1)) if folds > 1 else 0
    out = []
    offsets = [0] if folds <= 1 else list(range(0, span + 1, step))[:folds]
    for off in offsets:
        end = min_train + off
        if end + horizon > n:
            continue
        out.append((prices[:end], prices[end : end + horizon]))
    return out


def evaluate_candidate(func, folds, horizon: int):
    """返回该方案在各折上的 MAPE 列表（只保留成功折）。"""
    errors = []
    for train, actual in folds:
        try:
            pred = func(train, horizon)
        except Exception:
            continue
        if not pred or any(v <= 0 or v != v for v in pred):
            continue
        errors.append(mape(actual, pred))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA_FILE))
    parser.add_argument("--items", type=int, default=30)
    parser.add_argument("--folds", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--min-train", type=int, default=150)
    args = parser.parse_args()

    grouped = group_by_item(load_market_data(args.data))
    names = sorted(grouped)[: args.items]

    # 每个方案 × 每个标的一行；配对比较时只用「所有方案都成功」的折。
    per_candidate: dict[str, list[tuple[str, int, float]]] = {k: [] for k in CANDIDATES}

    for name in names:
        folds = build_folds(grouped[name], args.horizon, args.folds, args.min_train)
        for fold_index, (train, actual) in enumerate(folds):
            for key, func in CANDIDATES.items():
                try:
                    pred = func(train, args.horizon)
                    if not pred or any(v <= 0 or v != v for v in pred):
                        continue
                    per_candidate[key].append((name, fold_index, mape(actual, pred)))
                except Exception:
                    continue

    # 只保留所有方案都成功的 (item, fold)，保证严格配对
    common = None
    for key in CANDIDATES:
        keys = {(a, b) for a, b, _ in per_candidate[key]}
        common = keys if common is None else (common & keys)
    common = common or set()

    table: dict[str, list[float]] = {}
    for key in CANDIDATES:
        table[key] = [e for a, b, e in per_candidate[key] if (a, b) in common]

    base = table["random_walk"]
    print(f"items={len(names)} folds_total={len(common)} horizon={args.horizon}")
    print(f"{'candidate':16s} {'mape':>9s} {'vs_rw':>9s} {'t_stat':>8s} {'wins':>7s}")
    print("-" * 54)

    rows = []
    for key, errs in table.items():
        if not errs:
            continue
        diffs = [b - e for b, e in zip(base, errs)]
        avg = mean(diffs)
        sd = pstdev(diffs) if len(diffs) > 1 else 0.0
        t = avg / (sd / sqrt(len(diffs))) if sd > 1e-12 else 0.0
        wins = sum(1 for d in diffs if d > 0) / len(diffs)
        rows.append((avg, key, mean(errs), t, wins))

    rows.sort(key=lambda r: -r[0])
    for avg, key, m, t, wins in rows:
        print(f"{key:16s} {m:9.5f} {avg:+9.5f} {t:+8.2f} {wins:6.1%}")

    print("-" * 54)
    winners = [r for r in rows if r[0] > 0 and r[3] > 2.0 and r[4] > 0.55 and r[1] != "random_walk"]
    if winners:
        print("显著优于随机漫步: " + ", ".join(r[1] for r in winners))
    else:
        print("没有任何方案显著优于随机漫步（t>2 且胜率>55%）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
