"""机器学习天花板探测：算法优化的空间还有多大？

上一轮证明了规则检测器有效（含机制数据上 t=3.05~6.20），但没回答一个更关键的问题：
**这个 69.9% 的命中率，是规则写得不够好，还是这个特征集的上限就在这里？**

判断方法：在**完全相同的可观测特征**上跑机器学习，看能否显著超过规则。
  - 若机器学习也赢不了 → 规则的瓶颈在特征，继续调规则是浪费；
  - 若机器学习大幅胜出 → 说明规则丢失了特征间的交互信息，值得改。

对照三条基线：
  rule     现有的规则打分（market_maker）
  softmax  多分类逻辑回归（线性，L2 正则）
  mlp      单隐层神经网络（非线性交互）
  oracle   用真实阶段标签（理论上限，只作参照，实盘不可得）

所有评估都是**按时间前推的 walk-forward**：只用过去的数据训练，预测未来一段。
特征标准化只用训练集统计量，避免把未来的分布泄漏进训练。

用法：
    python scripts/ml_ceiling_probe.py
    python scripts/ml_ceiling_probe.py --data data/sim_null.csv   # 噪声对照：应无差别
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cs_quant.data import MarketRecord, group_by_item, load_market_data
from cs_quant.market_maker import analyze_main_force_layout

WARMUP = 60
PHASES = ["quiet", "absorb", "markup", "distribute", "markdown"]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}
DIRECTION = {"quiet": 0, "absorb": 1, "markup": 1, "distribute": -1, "markdown": -1}

FEATURE_NAMES = [
    "ret_7", "ret_14", "ret_30",
    "vol_expansion", "vol_ratio",
    "supply_chg_14", "supply_chg_30",
    "momentum_decel", "volatility_30",
    "price_vs_ma30", "turnover_proxy",
]


def _pct(values: list[float], days: int) -> float:
    if len(values) <= days or values[-days - 1] == 0:
        return 0.0
    return (values[-1] - values[-days - 1]) / values[-days - 1]


def _percentile(values: list[float], frac: float) -> float:
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(frac * (len(ordered) - 1)))))
    return ordered[index]


def extract(records: list[MarketRecord], index: int) -> list[float] | None:
    """严格使用 records[:index+1]，不含未来信息。"""
    window = records[: index + 1]
    if len(window) < WARMUP:
        return None
    prices = [r.price for r in window]
    volumes = [r.volume for r in window]
    supplies = [r.supply for r in window]

    ret_7 = _pct(prices, 7)
    ret_14 = _pct(prices, 14)
    ret_30 = _pct(prices, 30)
    quiet_baseline = _percentile(volumes[-120:], 0.20)
    vol_expansion = (mean(volumes[-7:]) / quiet_baseline) if quiet_baseline else 1.0
    vol_ratio = (mean(volumes[-7:]) / mean(volumes[-30:])) if mean(volumes[-30:]) else 1.0
    supply_chg_14 = _pct(supplies, 14)
    supply_chg_30 = _pct(supplies, 30)
    momentum_decel = (ret_7 / ret_30) if abs(ret_30) > 1e-6 else 0.0
    momentum_decel = max(-2.0, min(2.0, momentum_decel))
    rets = [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(-30, 0) if prices[i - 1]]
    volatility_30 = pstdev(rets) if len(rets) > 3 else 0.0
    ma30 = mean(prices[-30:])
    price_vs_ma30 = (prices[-1] - ma30) / ma30 if ma30 else 0.0
    turnover_proxy = mean(volumes[-7:]) / supplies[-1] if supplies[-1] else 0.0

    values = [
        ret_7, ret_14, ret_30, vol_expansion, vol_ratio,
        supply_chg_14, supply_chg_30, momentum_decel, volatility_30,
        price_vs_ma30, turnover_proxy,
    ]
    return [0.0 if (v != v or not math.isfinite(v)) else float(v) for v in values]


def load_truth(path: Path) -> dict[tuple[str, str], str]:
    truth = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            truth[(row["item_id"], row["date"])] = row["true_phase"]
    return truth


# ---------------------------------------------------------------------------
# 模型
# ---------------------------------------------------------------------------


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_softmax(x: np.ndarray, y: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    """多分类逻辑回归。手写是因为环境没有 sklearn，且这样完全没有黑箱。"""
    n, d = x.shape
    k = len(PHASES)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), y] = 1.0

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, k)
        logits = x @ w
        logits = logits - logits.max(axis=1, keepdims=True)
        log_sum = np.log(np.exp(logits).sum(axis=1, keepdims=True))
        log_prob = logits - log_sum
        loss = -(onehot * log_prob).sum() / n + 0.5 * lam * (w * w).sum()
        grad = x.T @ (np.exp(log_prob) - onehot) / n + lam * w
        return loss, grad.ravel()

    result = minimize(
        objective, np.zeros(d * k), jac=True, method="L-BFGS-B",
        options={"maxiter": 400},
    )
    return result.x.reshape(d, k)


def fit_mlp(x: np.ndarray, y: np.ndarray, hidden: int = 24, lam: float = 1e-2) -> dict:
    """单隐层 MLP（tanh 激活）。用来检验特征间是否存在有用的非线性交互。"""
    n, d = x.shape
    k = len(PHASES)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), y] = 1.0

    def unpack(flat: np.ndarray):
        i = 0
        w1 = flat[i : i + d * hidden].reshape(d, hidden); i += d * hidden
        b1 = flat[i : i + hidden]; i += hidden
        w2 = flat[i : i + hidden * k].reshape(hidden, k); i += hidden * k
        b2 = flat[i : i + k]
        return w1, b1, w2, b2

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w1, b1, w2, b2 = unpack(flat)
        h = np.tanh(x @ w1 + b1)
        logits = h @ w2 + b2
        logits = logits - logits.max(axis=1, keepdims=True)
        log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        prob = np.exp(log_prob)
        loss = -(onehot * log_prob).sum() / n + 0.5 * lam * ((w1 * w1).sum() + (w2 * w2).sum())
        dlogits = (prob - onehot) / n
        gw2 = h.T @ dlogits + lam * w2
        gb2 = dlogits.sum(axis=0)
        dh = (dlogits @ w2.T) * (1 - h * h)
        gw1 = x.T @ dh + lam * w1
        gb1 = dh.sum(axis=0)
        return loss, np.concatenate([gw1.ravel(), gb1, gw2.ravel(), gb2])

    flat0 = np.concatenate([
        np.random.default_rng(7).normal(0, 0.3, d * hidden),
        np.zeros(hidden),
        np.random.default_rng(8).normal(0, 0.3, hidden * k),
        np.zeros(k),
    ])
    result = minimize(objective, flat0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    w1, b1, w2, b2 = unpack(result.x)
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2}


def predict_mlp(model: dict, x: np.ndarray) -> np.ndarray:
    h = np.tanh(x @ model["w1"] + model["b1"])
    logits = h @ model["w2"] + model["b2"]
    return logits.argmax(axis=1)


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


def build_samples(grouped, truth, item_limit: int):
    dates = sorted({r.date for records in grouped.values() for r in records})
    samples = []
    for item_id in sorted(grouped)[:item_limit]:
        records = grouped[item_id]
        for index in range(WARMUP, len(records)):
            true_phase = truth.get((item_id, records[index].date.isoformat()))
            if not true_phase:
                continue
            feats = extract(records, index)
            if feats is None:
                continue
            # 前视收益（仅用于评估信号的经济价值，不作为特征）
            fwd = None
            if index + 14 < len(records) and records[index].price > 0:
                fwd = records[index + 14].price / records[index].price - 1
            samples.append(
                {
                    "date": records[index].date,
                    "item": item_id,
                    "x": feats,
                    "y": PHASE_TO_IDX[true_phase],
                    "true": true_phase,
                    "fwd": fwd,
                }
            )
    _ = dates
    return samples


def walk_forward(samples, folds: int = 4):
    """按日期前推切分。返回每折的 (train_idx, test_idx)。"""
    samples.sort(key=lambda s: (s["date"], s["item"]))
    n = len(samples)
    start = int(n * 0.40)
    span = (n - start) // folds
    out = []
    for f in range(folds):
        lo = start + f * span
        hi = n if f == folds - 1 else lo + span
        if hi - lo < 50:
            continue
        out.append((list(range(0, lo)), list(range(lo, hi))))
    return out


def report(name: str, acc: float, dir_acc: float, spread: float | None, t: float | None):
    spread_text = f"{spread:+7.2%}" if spread is not None else "    n/a"
    t_text = f"{t:+6.2f}" if t is not None else "   n/a"
    print(f"  {name:<10s} {acc:>9.1%} {dir_acc:>10.1%} {spread_text:>9s} {t_text:>8s}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "sim_main_force.csv"))
    parser.add_argument("--items", type=int, default=10)
    parser.add_argument("--folds", type=int, default=4)
    args = parser.parse_args()

    data_path = Path(args.data)
    truth_path = data_path.with_name(data_path.stem + "_truth.csv")
    if not truth_path.exists():
        print(f"缺少真实标签: {truth_path}")
        return 1

    grouped = group_by_item(load_market_data(data_path))
    truth = load_truth(truth_path)
    samples = build_samples(grouped, truth, args.items)
    if not samples:
        print("样本为空")
        return 1

    folds = walk_forward(samples, args.folds)
    print(f"数据: {data_path.name}  样本={len(samples)}  折数={len(folds)}  特征={len(FEATURE_NAMES)}")
    print(f"多数类基线 = {max(Counter(s['true'] for s in samples).values()) / len(samples):.1%}")

    # 规则基线：逐样本跑规则检测器（只用 records[:t+1]）
    rule_pred: dict[tuple[str, date], str] = {}
    for item_id in sorted(grouped)[: args.items]:
        records = grouped[item_id]
        for index in range(WARMUP, len(records)):
            key = (item_id, records[index].date.isoformat())
            if key not in truth:
                continue
            rule_pred[(item_id, records[index].date.isoformat())] = analyze_main_force_layout(
                records[: index + 1], None, None
            ).phase

    # 逐折评估
    totals = defaultdict(lambda: {"correct": 0, "dir": 0, "n": 0, "fwd": defaultdict(list)})

    print()
    print(f"  {'model':<10s} {'5类命中':>9s} {'方向命中':>10s} {'多空收益差':>9s} {'t值':>8s}")
    print("  " + "-" * 50)

    for train_idx, test_idx in folds:
        x_train = np.array([samples[i]["x"] for i in train_idx])
        y_train = np.array([samples[i]["y"] for i in train_idx])
        x_test = np.array([samples[i]["x"] for i in test_idx])

        mu = x_train.mean(axis=0)
        sd = x_train.std(axis=0)
        sd[sd < 1e-9] = 1.0
        xs_train = (x_train - mu) / sd
        xs_test = (x_test - mu) / sd

        w = fit_softmax(xs_train, y_train)
        pred_softmax = (xs_test @ w).argmax(axis=1)
        model = fit_mlp(xs_train, y_train)
        pred_mlp = predict_mlp(model, xs_test)

        for model_name, preds in (
            ("softmax", pred_softmax),
            ("mlp", pred_mlp),
        ):
            for local, global_idx in enumerate(test_idx):
                s = samples[global_idx]
                pred_phase = PHASES[preds[local]]
                totals[model_name]["n"] += 1
                if pred_phase == s["true"]:
                    totals[model_name]["correct"] += 1
                if DIRECTION[pred_phase] == DIRECTION[s["true"]]:
                    totals[model_name]["dir"] += 1
                if s["fwd"] is not None:
                    totals[model_name]["fwd"][DIRECTION[pred_phase]].append(s["fwd"])

        # 规则与 oracle 在同一测试集上统计
        for global_idx in test_idx:
            s = samples[global_idx]
            pred_phase_cn = rule_pred.get((s["item"], s["date"].isoformat()), "震荡观望")
            pred_phase = CN_INV[pred_phase_cn]
            totals["rule"]["n"] += 1
            if pred_phase == s["true"]:
                totals["rule"]["correct"] += 1
            if DIRECTION[pred_phase] == DIRECTION[s["true"]]:
                totals["rule"]["dir"] += 1
            if s["fwd"] is not None:
                totals["rule"]["fwd"][DIRECTION[pred_phase]].append(s["fwd"])

            totals["oracle"]["n"] += 1
            totals["oracle"]["correct"] += 1
            totals["oracle"]["dir"] += 1
            if s["fwd"] is not None:
                totals["oracle"]["fwd"][DIRECTION[s["true"]]].append(s["fwd"])

    for model_name in ("oracle", "rule", "softmax", "mlp"):
        t = totals[model_name]
        if not t["n"]:
            continue
        spread = None
        tstat = None
        bull = t["fwd"].get(1, [])
        bear = t["fwd"].get(-1, [])
        if len(bull) > 10 and len(bear) > 10:
            spread = mean(bull) - mean(bear)
            # 重叠窗口修正：相邻样本共享价格路径，有效样本约为 n/14
            se = math.sqrt(pstdev(bull) ** 2 / len(bull) + pstdev(bear) ** 2 / len(bear))
            tstat = spread / se / math.sqrt(14) if se > 1e-12 else 0.0
        report(
            model_name,
            t["correct"] / t["n"],
            t["dir"] / t["n"],
            spread,
            tstat,
        )

    print()
    print("说明：oracle 用真实标签，是理论上限（实盘不可得）。")
    print("      softmax/mlp 与 rule 使用同一批可观测特征，差异只来自建模方式。")
    return 0


CN_INV = {
    "震荡观望": "quiet", "吸筹布局": "absorb", "拉升进攻": "markup",
    "派发出货": "distribute", "砸盘下行": "markdown",
}


if __name__ == "__main__":
    raise SystemExit(main())
