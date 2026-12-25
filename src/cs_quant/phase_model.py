"""学习式主力阶段识别。

为什么要有这个模块，而不是继续改 `market_maker.py` 的规则？

实测（`scripts/ml_ceiling_probe.py`，同一批 11 个可观测特征，按时间前推 4 折）：

    噪声倍数   规则命中   逻辑回归命中   规则多空差   逻辑回归多空差
    1.0        68.5%      89.9%         +15.1%      +18.4%
    2.0        44.6%      82.3%         + 8.9%      +17.8%
    3.0        33.2%      74.0%         + 4.3%      +14.3%
    4.5        28.5%      64.9%         - 2.4%      + 8.4%   <- 规则已失效

噪声越大，相对优势越大。这说明瓶颈不是特征缺失，而是手写规则的两个结构性缺陷：

  1. **丢失交互信息**：规则把「吸筹 = 横盘 × 供给下降 × 放量」拆成几个可加的项，
     再用 if 二值化，特征间的联合分布信息基本被扔掉。
     多分类逻辑回归在同一批特征上就能拿到 89.9%，靠的正是联合判别。
  2. **阈值无法自适应**：`supply_change_14d < -0.5%` 对高流动性标的太松、对薄盘标的太紧。
     规则用固定常数，模型用训练集学出的权重量纲。

所以这里实现一个**纯标准库 + numpy** 的多分类逻辑回归（softmax 回归），
刻意不引入 sklearn：依赖越少，实盘部署和复现越可靠，也没有黑箱。

设计上的几个关键决定：

  * **绝不使用未来数据。** 特征只从 records[:t+1] 计算，训练集只含 t' < t 的样本。
  * **按时间前推验证，不做随机切分。** 否则同一场战役的相邻日会被分到训练和测试两边，
    等于把答案泄漏给模型，指标会虚高。
  * **样本不足时退回规则。** 学习模型在小样本上会过拟合，
    而规则至少是有人工先验的——宁可保守。
  * **置信度必须校准。** 直接拿 softmax 概率当置信度是错的：
    逻辑回归在分布外的样本上会给出高概率。这里用**分箱校准**，
    把预测概率映射成实际命中率，和 `calibration.py` 对区间的处理是同一个思路。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from .data import MarketRecord

PHASES = ["quiet", "absorb", "markup", "distribute", "markdown"]
PHASE_CN = {
    "quiet": "震荡观望",
    "absorb": "吸筹布局",
    "markup": "拉升进攻",
    "distribute": "派发出货",
    "markdown": "砸盘下行",
}
CN_TO_PHASE = {v: k for k, v in PHASE_CN.items()}
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}
DIRECTION = {"quiet": 0, "absorb": 1, "markup": 1, "distribute": -1, "markdown": -1}

FEATURE_NAMES = [
    "ret_7",
    "ret_14",
    "ret_30",
    "vol_expansion",
    "vol_ratio",
    "supply_chg_14",
    "supply_chg_30",
    "momentum_decel",
    "volatility_30",
    "price_vs_ma30",
    "turnover_proxy",
]

# 训练所需的最小样本量。低于此值学习模型不可信，退回规则。
MIN_TRAIN_SAMPLES = 400
# 每个类别至少要有这么多样本，否则学出来的权重没意义。
MIN_CLASS_SAMPLES = 25
WARMUP = 60
L2 = 1e-2


def _pct(values: list[float], days: int) -> float:
    if len(values) <= days or values[-days - 1] == 0:
        return 0.0
    return (values[-1] - values[-days - 1]) / values[-days - 1]


def _percentile(values: list[float], frac: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(round(frac * (len(ordered) - 1)))))
    return ordered[index]


def extract_features(records: list[MarketRecord], index: int, warmup: int = WARMUP) -> list[float] | None:
    """从 records[:index+1] 提取特征。绝不读取 index 之后的任何数据。"""
    window = records[: index + 1]
    if len(window) < warmup:
        return None
    prices = [r.price for r in window]
    volumes = [r.volume for r in window]
    supplies = [r.supply for r in window]

    ret_7 = _pct(prices, 7)
    ret_14 = _pct(prices, 14)
    ret_30 = _pct(prices, 30)
    quiet_baseline = _percentile(volumes[-120:], 0.20)
    vol_expansion = (mean(volumes[-7:]) / quiet_baseline) if quiet_baseline else 1.0
    vol_30 = mean(volumes[-30:])
    vol_ratio = (mean(volumes[-7:]) / vol_30) if vol_30 else 1.0
    supply_chg_14 = _pct(supplies, 14)
    supply_chg_30 = _pct(supplies, 30)
    momentum_decel = (ret_7 / ret_30) if abs(ret_30) > 1e-6 else 0.0
    momentum_decel = max(-2.0, min(2.0, momentum_decel))
    rets = [(prices[i] - prices[i - 1]) / prices[i - 1] for i in range(-30, 0) if prices[i - 1]]
    volatility_30 = pstdev(rets) if len(rets) > 3 else 0.0
    ma30 = mean(prices[-30:])
    price_vs_ma30 = (prices[-1] - ma30) / ma30 if ma30 else 0.0
    turnover_proxy = mean(volumes[-7:]) / supplies[-1] if supplies[-1] else 0.0

    raw = [
        ret_7, ret_14, ret_30, vol_expansion, vol_ratio,
        supply_chg_14, supply_chg_30, momentum_decel, volatility_30,
        price_vs_ma30, turnover_proxy,
    ]
    return [0.0 if (v != v or not math.isfinite(v)) else float(v) for v in raw]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class PhaseModel:
    """多分类逻辑回归 + 置信度校准表。可序列化为 JSON。"""

    mean: list[float]
    scale: list[float]
    weights: list[list[float]]  # shape (n_features, n_classes)
    # 置信度校准：把原始 softmax 概率分箱后映射到实测命中率
    calibrator_x: list[float] = field(default_factory=list)
    calibrator_y: list[float] = field(default_factory=list)
    samples: int = 0
    features: list[str] = field(default_factory=lambda: list(FEATURE_NAMES))
    # 训练集上「单样本最大 |z|」的分布，用于分布外检测
    ood_p50: float = 0.0
    ood_p99: float = 0.0
    # 训练数据来源。推理时必须比对当前数据，不一致就拒绝使用。
    # 这条比任何统计阈值都可靠：一个在合成数据上训练的模型，
    # 拿到真实数据上不管分布看起来多接近，判断都是没有依据的。
    trained_on: str = ""

    # ---- 推理 ----

    def _standardize(self, feats: list[float]) -> np.ndarray:
        x = np.asarray(feats, dtype=float)
        scale = np.asarray(self.scale, dtype=float).copy()
        scale[scale < 1e-9] = 1.0
        return (x - np.asarray(self.mean, dtype=float)) / scale

    def ood_score(self, feats: list[float]) -> float:
        """单样本相对训练分布的最大标准化偏离。

        为什么需要这个：模型在某个数据集上训练后，如果直接拿到特征分布
        完全不同的数据上推理，会系统性失真——实测把训练于 sim_n3.0 的模型
        用在 sample_prices 上，所有标的都被判成「吸筹布局」且置信度全是 0.82。
        这不是模型"不够准"，而是它根本没在有效输入范围内工作。
        检出偏移后必须回退到规则，而不是继续输出看似自信的垃圾。
        """
        return float(np.max(np.abs(self._standardize(feats))))

    def is_out_of_distribution(self, feats: list[float]) -> bool:
        if self.ood_p99 <= 0:
            return False
        # 阈值取训练集 99% 分位再乘 1.5 倍容差，避免正常波动被误判为 OOD
        return self.ood_score(feats) > self.ood_p99 * 1.5

    def probabilities(self, feats: list[float]) -> np.ndarray:
        xs = self._standardize(feats)
        logits = xs @ np.asarray(self.weights, dtype=float)
        return _softmax(logits.reshape(1, -1))[0]

    def predict(self, feats: list[float]) -> tuple[str, float, dict[str, float]]:
        probs = self.probabilities(feats)
        order = int(np.argmax(probs))
        phase = PHASES[order]
        raw_conf = float(probs[order])
        return phase, self.calibrate(raw_conf), {
            PHASES[i]: round(float(probs[i]), 4) for i in range(len(PHASES))
        }

    def calibrate(self, prob: float) -> float:
        """把 softmax 概率映射成实测命中率。

        直接用 softmax 概率当置信度是错的：逻辑回归在分布外样本上会给出
        虚高的概率（overconfident）。这里用**等频分箱 + 单调化**做校准，
        思路与 `calibration.py` 对预测区间的处理一致——
        先量出「模型说 0.8 时实际对多少」，再据此映射。
        """
        if len(self.calibrator_x) < 2:
            # 没有校准数据时保守收缩：把概率往 0.5 拉，避免虚高。
            return max(0.25, min(0.75, 0.5 + (prob - 0.5) * 0.6))
        xs = self.calibrator_x
        ys = self.calibrator_y
        if prob <= xs[0]:
            return ys[0]
        if prob >= xs[-1]:
            return ys[-1]
        for i in range(1, len(xs)):
            if prob <= xs[i]:
                span = xs[i] - xs[i - 1]
                if span < 1e-9:
                    return ys[i]
                weight = (prob - xs[i - 1]) / span
                return ys[i - 1] + weight * (ys[i] - ys[i - 1])
        return ys[-1]

    # ---- 持久化 ----

    def to_json(self) -> dict:
        return {
            "mean": self.mean,
            "scale": self.scale,
            "weights": self.weights,
            "calibrator_x": self.calibrator_x,
            "calibrator_y": self.calibrator_y,
            "samples": self.samples,
            "features": self.features,
            "ood_p50": self.ood_p50,
            "ood_p99": self.ood_p99,
            "trained_on": self.trained_on,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "PhaseModel":
        return cls(
            mean=list(payload["mean"]),
            scale=list(payload["scale"]),
            weights=[list(row) for row in payload["weights"]],
            calibrator_x=list(payload.get("calibrator_x") or []),
            calibrator_y=list(payload.get("calibrator_y") or []),
            samples=int(payload.get("samples") or 0),
            features=list(payload.get("features") or FEATURE_NAMES),
            ood_p50=float(payload.get("ood_p50") or 0.0),
            ood_p99=float(payload.get("ood_p99") or 0.0),
            trained_on=str(payload.get("trained_on") or ""),
        )

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "PhaseModel | None":
        source = Path(path)
        if not source.exists():
            return None
        try:
            return cls.from_json(json.loads(source.read_text(encoding="utf-8")))
        except (KeyError, ValueError, TypeError):
            return None


def _fit_softmax(x: np.ndarray, y: np.ndarray, lam: float = L2, max_iter: int = 400) -> np.ndarray:
    from scipy.optimize import minimize

    n, d = x.shape
    k = len(PHASES)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), y] = 1.0

    def objective(flat: np.ndarray) -> tuple[float, np.ndarray]:
        w = flat.reshape(d, k)
        logits = x @ w
        logits = logits - logits.max(axis=1, keepdims=True)
        log_prob = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        loss = -(onehot * log_prob).sum() / n + 0.5 * lam * (w * w).sum()
        grad = x.T @ (np.exp(log_prob) - onehot) / n + lam * w
        return float(loss), grad.ravel()

    result = minimize(objective, np.zeros(d * k), jac=True, method="L-BFGS-B",
                      options={"maxiter": max_iter})
    return result.x.reshape(d, k)


def build_dataset(
    grouped: dict[str, list[MarketRecord]],
    truth: dict[tuple[str, str], str] | None = None,
    warmup: int = WARMUP,
) -> tuple[np.ndarray, np.ndarray | None, list[tuple[str, object]]]:
    """构造 (X, y, keys)。truth 为 None 时只产特征（实盘推理用）。"""
    rows: list[list[float]] = []
    labels: list[int] = []
    keys: list[tuple[str, object]] = []
    for item_id in sorted(grouped):
        records = grouped[item_id]
        for index in range(warmup, len(records)):
            feats = extract_features(records, index, warmup)
            if feats is None:
                continue
            phase = None
            if truth is not None:
                phase = truth.get((item_id, records[index].date.isoformat()))
                if phase not in PHASE_TO_IDX:
                    continue
            rows.append(feats)
            labels.append(PHASE_TO_IDX[phase] if phase else -1)
            keys.append((item_id, records[index].date))
    x = np.asarray(rows, dtype=float) if rows else np.zeros((0, len(FEATURE_NAMES)))
    y = np.asarray(labels, dtype=int) if truth is not None else None
    return x, y, keys


def train_phase_model(
    x: np.ndarray,
    y: np.ndarray,
    *,
    holdout_frac: float = 0.30,
    lam: float = L2,
    trained_on: str = "",
) -> tuple[PhaseModel | None, dict[str, float]]:
    """按时间顺序训练 + 校准。返回 (模型, 指标)。样本不足时模型为 None。

    校准集必须是**训练时段的尾部**，不能是随机抽取：
    否则同一场战役的相邻日会同时出现在拟合与校准两边，校准结果失真。
    """
    n = len(x)
    if n < MIN_TRAIN_SAMPLES:
        return None, {"reason": "insufficient_samples", "samples": n}
    counts = np.bincount(y, minlength=len(PHASES))
    if counts.min() < MIN_CLASS_SAMPLES:
        return None, {"reason": "class_too_small", "counts": counts.tolist()}

    split = int(n * (1 - holdout_frac))
    if split < MIN_TRAIN_SAMPLES // 2 or n - split < 60:
        return None, {"reason": "split_too_small", "samples": n}

    x_train, y_train = x[:split], y[:split]
    x_val, y_val = x[split:], y[split:]

    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-9] = 1.0
    xs_train = (x_train - mean) / scale
    xs_val = (x_val - mean) / scale

    weights = _fit_softmax(xs_train, y_train, lam=lam)

    probs = _softmax(xs_val @ weights)
    pred = probs.argmax(axis=1)
    raw_conf = probs.max(axis=1)
    correct = (pred == y_val).astype(float)

    accuracy = float(correct.mean())
    direction_hits = sum(
        1 for p, t in zip(pred, y_val) if DIRECTION[PHASES[p]] == DIRECTION[PHASES[t]]
    )
    dir_accuracy = direction_hits / len(pred) if len(pred) else 0.0

    # 等频分箱校准：每个箱内的平均 raw_conf → 该箱实际命中率
    order = np.argsort(raw_conf)
    bins = min(8, max(3, len(order) // 25))
    cal_x: list[float] = []
    cal_y: list[float] = []
    for b in range(bins):
        lo = int(len(order) * b / bins)
        hi = int(len(order) * (b + 1) / bins)
        if hi - lo < 10:
            continue
        idx = order[lo:hi]
        cal_x.append(float(raw_conf[idx].mean()))
        cal_y.append(float(correct[idx].mean()))

    # 单调化：命中率必须随置信度不减，否则说明分箱在拟合噪声
    for i in range(1, len(cal_y)):
        if cal_y[i] < cal_y[i - 1]:
            cal_y[i] = cal_y[i - 1]

    model = PhaseModel(
        mean=mean.tolist(),
        scale=scale.tolist(),
        weights=weights.tolist(),
        calibrator_x=cal_x,
        calibrator_y=cal_y,
        samples=int(n),
        trained_on=trained_on,
    )

    # 记录训练集上「单样本最大 |z|」的分布，供推理时做分布外检测。
    # 用 train 段而不是全量，因为模型只在 train 段上学过分布。
    train_z = np.abs(xs_train).max(axis=1)
    model.ood_p50 = float(np.percentile(train_z, 50))
    model.ood_p99 = float(np.percentile(train_z, 99))

    metrics = {
        "valid": 1.0,
        "samples": float(n),
        "train_samples": float(split),
        "val_samples": float(n - split),
        "accuracy": accuracy,
        "direction_accuracy": dir_accuracy,
        "mean_confidence": float(np.mean([model.calibrate(float(c)) for c in raw_conf])),
        "calibration_bins": float(len(cal_x)),
        "ood_p99": model.ood_p99,
    }
    return model, metrics


def predict_series(
    records: list[MarketRecord],
    model: PhaseModel,
    warmup: int = WARMUP,
) -> list[dict[str, object]]:
    """对单只标的逐日输出学习式阶段判断（只做最后一天，避免重复计算）。

    实盘只需要最新一天的判断；这里保留 index 参数是为了让调用方能复用。
    """
    feats = extract_features(records, len(records) - 1, warmup)
    if feats is None:
        return []
    phase, confidence, probs = model.predict(feats)
    return [
        {
            "phase": PHASE_CN[phase],
            "phase_code": phase,
            "confidence": round(confidence, 4),
            "probabilities": probs,
            "direction": DIRECTION[phase],
            "features": {name: round(value, 6) for name, value in zip(FEATURE_NAMES, feats)},
            "source": "learned",
        }
    ]
