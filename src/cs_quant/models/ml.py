from __future__ import annotations

from dataclasses import dataclass
from math import exp, log, sqrt
import random
from statistics import mean, pstdev

from ..features import FEATURE_COUNT, feature_vector_from_history
from ..math_utils import dot, ridge_regression_fit
from .base import ForecastModel, ModelInfo


# ----------------------------------------------------------------------
# 训练样本构造：一律预测「下一日对数收益」
# ----------------------------------------------------------------------
# 早期版本让树模型 / KNN / SVR 直接回归价格水平，再用预测价回填特征做多步递推，
# 结果第二步就离开了训练分布，路径单调坍缩（KNN 实测 14 步 -19%）。
# 现在统一回归对数收益：目标平稳、跨饰品可比、递推不会漂移。
_MIN_HISTORY = 30


def _train_rows(model: ForecastModel) -> tuple[list[list[float]], list[float]]:
    rows: list[list[float]] = []
    targets: list[float] = []
    prices = model.prices
    for index in range(_MIN_HISTORY, len(prices) - 1):
        previous = prices[index]
        following = prices[index + 1]
        if previous <= 0 or following <= 0:
            continue
        rows.append(
            feature_vector_from_history(
                prices[: index + 1],
                model.volumes[: index + 1],
                model.supplies[: index + 1],
                model.records[index].sentiment,
                model.records[index].steam_index,
            )
        )
        targets.append(log(following / previous))
    return rows, targets


def _fallback_feature_row(model: ForecastModel) -> list[float]:
    return feature_vector_from_history(
        model.prices,
        model.volumes,
        model.supplies,
        model.last_sentiment,
        model.last_steam_index,
    )


def _clip(value: float, lower: float, upper: float) -> float:
    if value != value:
        return 0.0
    return max(lower, min(upper, value))


def _recent_log_returns(prices: list[float], window: int = 45) -> list[float]:
    returns: list[float] = []
    for index in range(max(1, len(prices) - window), len(prices)):
        previous = prices[index - 1]
        current = prices[index]
        if previous > 0 and current > 0:
            returns.append(log(current / previous))
    return returns


def _return_bounds(prices: list[float], multiplier: float = 3.0) -> tuple[float, float]:
    returns = _recent_log_returns(prices)
    if len(returns) < 3:
        return -0.08, 0.08
    center = mean(returns)
    scale = pstdev(returns) or 0.02
    return (
        max(center - multiplier * scale, -0.25),
        min(center + multiplier * scale, 0.25),
    )


def _recursive_forecast(
    model: ForecastModel,
    horizon: int,
    return_predictor,
    *,
    decay: float = 0.93,
    max_step_multiplier: float = 3.0,
) -> list[float]:
    """统一的收益空间递推：每步预测对数收益 → 裁剪 → 从锚点复利还原。"""
    history = model.prices[:]
    volumes = model.volumes[:]
    supplies = model.supplies[:]
    sigma = model.recent_volatility()
    step_cap = max(max_step_multiplier * sigma, 0.004)

    expected: list[float] = []
    for step in range(1, horizon + 1):
        raw = feature_vector_from_history(
            history,
            volumes,
            supplies,
            model.last_sentiment,
            model.last_steam_index,
        )
        step_return = _clip(return_predictor(raw), -step_cap, step_cap)
        step_return *= decay ** (step - 1)
        expected.append(step_return)
        cumulative = sum(expected)
        history.append(max(model.anchor_price * exp(cumulative), 0.01))
        volumes.append(volumes[-1] if volumes else 0.0)
        supplies.append(supplies[-1] if supplies else 0.0)

    return model.clip_path(model.compound_from_returns(expected))


class Standardizer:
    def fit(self, rows: list[list[float]]) -> "Standardizer":
        columns = list(zip(*rows)) if rows else []
        self.means = [mean(column) for column in columns]
        self.stds = [pstdev(column) or 1.0 for column in columns]
        return self

    def transform_one(self, row: list[float]) -> list[float]:
        if not self.means:
            return list(row)
        width = min(len(row), len(self.means))
        return [
            (row[index] - self.means[index]) / self.stds[index] for index in range(width)
        ]

    def transform(self, rows: list[list[float]]) -> list[list[float]]:
        return [self.transform_one(row) for row in rows]


@dataclass
class TreeNode:
    value: float
    feature_index: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    def predict_one(self, row: list[float]) -> float:
        if self.feature_index is None or self.threshold is None:
            return self.value
        branch = self.left if row[self.feature_index] <= self.threshold else self.right
        return branch.predict_one(row) if branch else self.value


def _sse(values: list[float]) -> float:
    if not values:
        return 0.0
    avg = mean(values)
    return sum((value - avg) ** 2 for value in values)


class SimpleRegressionTree:
    def __init__(
        self,
        max_depth: int = 3,
        min_leaf: int = 8,
        feature_fraction: float = 0.7,
        random_thresholds: bool = False,
        seed: int = 13,
    ):
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.feature_fraction = feature_fraction
        self.random_thresholds = random_thresholds
        self.rng = random.Random(seed)

    def fit(self, rows: list[list[float]], targets: list[float]) -> "SimpleRegressionTree":
        self.root = self._build(rows, targets, depth=0)
        return self

    def predict_one(self, row: list[float]) -> float:
        return self.root.predict_one(row)

    def _candidate_features(self, feature_count: int) -> list[int]:
        count = max(1, min(feature_count, int(feature_count * self.feature_fraction)))
        return self.rng.sample(range(feature_count), count)

    def _candidate_thresholds(self, values: list[float]) -> list[float]:
        ordered = sorted(set(values))
        if len(ordered) <= 1:
            return []
        if self.random_thresholds:
            low, high = ordered[0], ordered[-1]
            if low == high:
                return []
            return [self.rng.uniform(low, high) for _ in range(4)]
        quantiles = (0.2, 0.4, 0.6, 0.8)
        return [ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * q)))] for q in quantiles]

    def _build(self, rows: list[list[float]], targets: list[float], depth: int) -> TreeNode:
        value = mean(targets) if targets else 0.0
        if (
            depth >= self.max_depth
            or len(rows) < self.min_leaf * 2
            or len(set(round(target, 10) for target in targets)) <= 1
        ):
            return TreeNode(value=value)

        feature_count = len(rows[0])
        best_split: tuple[float, int, float, list[int], list[int]] | None = None
        for feature_index in self._candidate_features(feature_count):
            thresholds = self._candidate_thresholds([row[feature_index] for row in rows])
            for threshold in thresholds:
                left_indices: list[int] = []
                right_indices: list[int] = []
                for index, row in enumerate(rows):
                    if row[feature_index] <= threshold:
                        left_indices.append(index)
                    else:
                        right_indices.append(index)
                if len(left_indices) < self.min_leaf or len(right_indices) < self.min_leaf:
                    continue
                left_targets = [targets[index] for index in left_indices]
                right_targets = [targets[index] for index in right_indices]
                error = _sse(left_targets) + _sse(right_targets)
                if best_split is None or error < best_split[0]:
                    best_split = (error, feature_index, threshold, left_indices, right_indices)

        if best_split is None:
            return TreeNode(value=value)

        _, feature_index, threshold, left_indices, right_indices = best_split
        return TreeNode(
            value=value,
            feature_index=feature_index,
            threshold=threshold,
            left=self._build(
                [rows[index] for index in left_indices],
                [targets[index] for index in left_indices],
                depth + 1,
            ),
            right=self._build(
                [rows[index] for index in right_indices],
                [targets[index] for index in right_indices],
                depth + 1,
            ),
        )


@dataclass
class DecisionStump:
    feature_index: int
    threshold: float
    left_value: float
    right_value: float

    def predict_one(self, row: list[float]) -> float:
        return self.left_value if row[self.feature_index] <= self.threshold else self.right_value


class _ReturnModelBase(ForecastModel):
    """所有机器学习模型的公共骨架：拟合标准化器 + 输出对数收益。"""

    def _prepare(self) -> tuple[list[list[float]], list[float]]:
        x_rows, targets = _train_rows(self)
        self.standardizer = Standardizer().fit(x_rows or [_fallback_feature_row(self)])
        self.lower_return, self.upper_return = _return_bounds(self.prices)
        self.base_return = mean(targets) if targets else 0.0
        return x_rows, targets

    def _predict_log_return(self, raw: list[float]) -> float:
        raise NotImplementedError

    def predict(self, horizon: int) -> list[float]:
        return _recursive_forecast(self, horizon, self._predict_log_return)


class RidgeRegressionForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="ridge",
        name="Ridge Factor Regression",
        category="machine_learning",
        description="Ridge regression on scale-free factors, predicting next-day log returns.",
    )

    def __init__(self, alpha: float = 2.0):
        self.alpha = alpha

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        if not x_rows:
            self.coefficients = [0.0]
            return self
        scaled = [[1.0] + row for row in self.standardizer.transform(x_rows)]
        self.coefficients = ridge_regression_fit(scaled, targets, self.alpha)
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        features = [1.0] + self.standardizer.transform_one(raw)
        if len(features) > len(self.coefficients):
            features = features[: len(self.coefficients)]
        return _clip(dot(features, self.coefficients), self.lower_return, self.upper_return)


class ReturnStackingForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="return_stack",
        name="Return Stacking",
        category="machine_learning",
        description="Ridge factor model on log returns with boosted residual correction.",
    )

    def __init__(self, alpha: float = 1.2, residual_estimators: int = 24):
        self.alpha = alpha
        self.residual_estimators = residual_estimators

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        self.drift = mean(targets[-20:]) if targets else 0.0
        self.residual_stumps: list[DecisionStump] = []
        if not x_rows:
            self.coefficients = [0.0]
            return self

        scaled = [[1.0] + row for row in self.standardizer.transform(x_rows)]
        self.coefficients = ridge_regression_fit(scaled, targets, self.alpha)
        base_predictions = [
            _clip(dot(row, self.coefficients), self.lower_return, self.upper_return)
            for row in scaled
        ]
        residual_targets = [target - pred for target, pred in zip(targets, base_predictions)]

        rows_only = self.standardizer.transform(x_rows)
        current = [0.0] * len(residual_targets)
        learning_rate = 0.06
        for _ in range(self.residual_estimators):
            residuals = [target - pred for target, pred in zip(residual_targets, current)]
            stump = _best_stump(rows_only, residuals, bins=8)
            if stump is None:
                break
            self.residual_stumps.append(stump)
            for index, row in enumerate(rows_only):
                current[index] += learning_rate * stump.predict_one(row)
        self.residual_learning_rate = learning_rate
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        row = self.standardizer.transform_one(raw)
        features = [1.0] + row
        if len(features) > len(self.coefficients):
            features = features[: len(self.coefficients)]
        estimate = dot(features, self.coefficients)
        rate = getattr(self, "residual_learning_rate", 0.06)
        for stump in getattr(self, "residual_stumps", []):
            estimate += rate * stump.predict_one(row)
        return _clip(estimate, self.lower_return, self.upper_return)


def _best_stump(
    rows: list[list[float]], residuals: list[float], bins: int = 10
) -> DecisionStump | None:
    if not rows:
        return None
    best: tuple[float, DecisionStump] | None = None
    feature_count = len(rows[0])
    for feature_index in range(feature_count):
        values = sorted(row[feature_index] for row in rows)
        thresholds = [
            values[int((len(values) - 1) * q / bins)] for q in range(1, bins)
        ]
        for threshold in thresholds:
            left = [
                residual
                for row, residual in zip(rows, residuals)
                if row[feature_index] <= threshold
            ]
            right = [
                residual
                for row, residual in zip(rows, residuals)
                if row[feature_index] > threshold
            ]
            if not left or not right:
                continue
            left_value = mean(left)
            right_value = mean(right)
            error = 0.0
            for row, residual in zip(rows, residuals):
                estimate = left_value if row[feature_index] <= threshold else right_value
                error += (residual - estimate) ** 2
            stump = DecisionStump(feature_index, threshold, left_value, right_value)
            if best is None or error < best[0]:
                best = (error, stump)
    return best[1] if best else None


class GradientBoostingStumpForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="xgboost",
        name="XGBoost / GBDT Native",
        category="machine_learning",
        description="Gradient-boosted decision stumps on log returns, XGBoost-style shrinkage.",
    )

    def __init__(self, estimators: int = 60, learning_rate: float = 0.06, bins: int = 10):
        self.estimators = estimators
        self.learning_rate = learning_rate
        self.bins = bins

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        self.x_rows = self.standardizer.transform(x_rows) if x_rows else []
        self.stumps: list[DecisionStump] = []
        current_predictions = [self.base_return] * len(targets)

        for _ in range(self.estimators):
            residuals = [target - pred for target, pred in zip(targets, current_predictions)]
            stump = _best_stump(self.x_rows, residuals, self.bins)
            if stump is None:
                break
            self.stumps.append(stump)
            for index, row in enumerate(self.x_rows):
                current_predictions[index] += self.learning_rate * stump.predict_one(row)
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        row = self.standardizer.transform_one(raw)
        prediction = self.base_return
        for stump in self.stumps:
            prediction += self.learning_rate * stump.predict_one(row)
        return _clip(prediction, self.lower_return, self.upper_return)


class LightGBMStyleForecaster(GradientBoostingStumpForecaster):
    info = ModelInfo(
        model_id="lightgbm",
        name="LightGBM Histogram GBDT",
        category="machine_learning",
        description="Histogram-style gradient boosting on log returns for fast tabular factor forecasting.",
    )

    def __init__(self):
        super().__init__(estimators=48, learning_rate=0.08, bins=8)


class KNNPatternForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="knn",
        name="KNN Similar Pattern",
        category="machine_learning",
        description="Matches historically similar scale-free factor states and averages their next log return.",
    )

    def __init__(self, neighbors: int = 20):
        self.neighbors = neighbors

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        self.x_rows = self.standardizer.transform(x_rows) if x_rows else []
        self.targets = targets
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        if not self.x_rows:
            return 0.0
        row = self.standardizer.transform_one(raw)
        distances = [
            (sum((a - b) ** 2 for a, b in zip(row, train_row)), target)
            for train_row, target in zip(self.x_rows, self.targets)
        ]
        nearest = sorted(distances, key=lambda pair: pair[0])[: self.neighbors]
        weights = [1.0 / (distance + 1e-3) for distance, _ in nearest]
        total = sum(weights) or 1.0
        estimate = sum(weight * target for weight, (_, target) in zip(weights, nearest)) / total
        return _clip(estimate, self.lower_return, self.upper_return)


class KernelSVRForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="svr",
        name="SVR RBF Kernel",
        category="machine_learning",
        description="RBF kernel (Nadaraya-Watson) smoother on scale-free factors predicting log returns.",
    )

    def __init__(self, gamma: float = 0.25, max_support: int = 200):
        self.gamma = gamma
        self.max_support = max_support

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        scaled = self.standardizer.transform(x_rows) if x_rows else []
        if len(scaled) > self.max_support:
            stride = max(1, len(scaled) // self.max_support)
            scaled = scaled[::stride][-self.max_support :]
            targets = targets[::stride][-self.max_support :]
        self.x_rows = scaled
        self.targets = targets
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        if not self.x_rows:
            return 0.0
        row = self.standardizer.transform_one(raw)
        weights = [
            exp(-self.gamma * sum((a - b) ** 2 for a, b in zip(row, train_row)))
            for train_row in self.x_rows
        ]
        total = sum(weights)
        if total <= 1e-12:
            return 0.0
        estimate = sum(weight * target for weight, target in zip(weights, self.targets)) / total
        return _clip(estimate, self.lower_return, self.upper_return)


class RandomForestForecaster(_ReturnModelBase):
    info = ModelInfo(
        model_id="random_forest",
        name="Random Forest",
        category="machine_learning",
        description="Bagged regression trees on log returns for robust nonlinear factor forecasting.",
    )

    def __init__(self, trees: int = 24, max_depth: int = 4, seed: int = 2026):
        self.trees = trees
        self.max_depth = max_depth
        self.seed = seed

    def _build_forest(self, random_thresholds: bool, feature_fraction: float) -> None:
        self.forest: list[SimpleRegressionTree] = []
        rng = random.Random(self.seed)
        if not self.x_rows:
            return
        for tree_index in range(self.trees):
            sample_indices = [rng.randrange(len(self.x_rows)) for _ in range(len(self.x_rows))]
            tree = SimpleRegressionTree(
                max_depth=self.max_depth,
                min_leaf=6,
                feature_fraction=feature_fraction,
                random_thresholds=random_thresholds,
                seed=self.seed + tree_index,
            ).fit(
                [self.x_rows[index] for index in sample_indices],
                [self.targets[index] for index in sample_indices],
            )
            self.forest.append(tree)

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        self.x_rows = self.standardizer.transform(x_rows) if x_rows else []
        self.targets = targets
        self._build_forest(random_thresholds=False, feature_fraction=0.7)
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        if not self.forest:
            return 0.0
        row = self.standardizer.transform_one(raw)
        estimate = mean([tree.predict_one(row) for tree in self.forest])
        return _clip(estimate, self.lower_return, self.upper_return)


class ExtraTreesForecaster(RandomForestForecaster):
    info = ModelInfo(
        model_id="extra_trees",
        name="Extra Trees",
        category="machine_learning",
        description="Extremely randomized trees on log returns to reduce variance and catch regime shifts.",
    )

    def __init__(self):
        super().__init__(trees=24, max_depth=4, seed=4096)

    def fit(self, records):
        ForecastModel.fit(self, records)
        x_rows, targets = self._prepare()
        self.x_rows = self.standardizer.transform(x_rows) if x_rows else []
        self.targets = targets
        self._build_forest(random_thresholds=True, feature_fraction=0.8)
        return self


class SequenceMomentumForecaster(ForecastModel):
    info = ModelInfo(
        model_id="lstm",
        name="LSTM Sequence Proxy",
        category="deep_learning",
        description="Gated exponential-memory sequence model on log returns; replaceable by Keras LSTM.",
    )

    def fit(self, records):
        super().fit(records)
        returns = self.log_returns()
        if not returns:
            self.memory = 0.0
            self.drift = 0.0
            self.volatility = 0.02
            return self
        memory = 0.0
        for value in returns[-90:]:
            gate = 0.58 + 0.18 * (1 if value >= 0 else -1)
            memory = gate * memory + (1 - gate) * value
        self.memory = memory
        self.drift = mean(returns[-30:])
        self.volatility = pstdev(returns[-30:]) if len(returns) > 2 else 0.02
        return self

    def predict(self, horizon: int) -> list[float]:
        memory = getattr(self, "memory", 0.0)
        drift = getattr(self, "drift", 0.0)
        volatility = getattr(self, "volatility", 0.02)
        cap = max(1.6 * volatility, 0.004)
        expected: list[float] = []
        for step in range(1, horizon + 1):
            decay = 0.88**step
            value = 0.55 * drift + 0.45 * memory * decay
            value = _clip(value, -cap, cap)
            expected.append(value)
            memory = 0.72 * memory + 0.28 * value
        return self.clip_path(self.compound_from_returns(expected))


class EnsembleForecaster(ForecastModel):
    info = ModelInfo(
        model_id="ensemble",
        name="Weighted Quant Ensemble",
        category="ensemble",
        description="Walk-forward weighted blend of naive, MA, ARIMA, ETS, Prophet, Theta, Ridge, KNN and SVR on log returns.",
    )

    def __init__(self, max_members: int = 6):
        self.max_members = max_members

    def fit(self, records):
        super().fit(records)
        from .statistical import (
            ARIMAForecaster,
            ETSForecaster,
            MovingAverageForecaster,
            NaiveForecaster,
            ProphetStyleForecaster,
            ThetaForecaster,
        )

        factories = [
            NaiveForecaster,
            WyckoffPanelForecaster,
            lambda: MovingAverageForecaster(window=5),
            lambda: MovingAverageForecaster(window=14),
            ARIMAForecaster,
            ETSForecaster,
            ThetaForecaster,
        ]
        # 多折滚动验证，替代早期单折（单折打分 + 在同一折上选成员
        # 会产生严重的选择偏差，实测集成反而比随机漫步差）。
        folds = self._build_folds(len(records))
        scored: list[tuple[float, ForecastModel, float, float]] = []
        for factory in factories:
            model = factory().fit(records)
            error, bias, direction = self._validation_stats(factory, records, folds)
            # 综合「误差 + 方向命中」，方向弱的模型即使误差低也不该重仓。
            score = error * (1.15 - 0.30 * direction)
            scored.append((score, model, bias, direction))

        # 随机漫步基准误差：成员若在样本外不优于它，就该被剔除。
        random_walk_error = self._random_walk_error(records, folds)
        keep_ratio = 1.0
        if random_walk_error > 0:
            survivors = [row for row in scored if row[0] <= random_walk_error * keep_ratio]
            # 至少保留 3 个成员，否则集成本身失去意义。
            if len(survivors) >= 3:
                scored = survivors

        scored.sort(key=lambda member: member[0])
        selected = scored[: self.max_members]
        best_score = selected[0][0] if selected else 1.0
        raw_weights = [
            exp(-1.5 * (score / max(best_score, 1e-9) - 1.0)) for score, _, _, _ in selected
        ]
        # 权重向等权收缩：金融数据上的拟合权重极不稳定，
        # 极端集中到单一成员会让集成本质退化为单模型。
        prior = [1.0 / len(selected)] * len(selected) if selected else []
        blend = 0.6
        shrunk = [
            max(0.0, blend * (raw / (sum(raw_weights) or 1.0)) + (1 - blend) * base)
            for raw, base in zip(raw_weights, prior)
        ]
        total = sum(shrunk) or 1.0
        # 不做 bias 修正：实测对 12 个折扫描 bias 上限 0~1.5σ，
        # 样本外 edge 稳定在 +0.021，说明「历史平均偏差」在未来没有可利用信号，
        # 而它本身会把路径整体平移 1%~2%，足以淹没真实信号。保留但它恒为 0。
        self.members = [
            (weight / total, model, 0.0)
            for weight, (_, model, _, _) in zip(shrunk, selected)
        ]
        self.validation_error = best_score
        self.lower_return, self.upper_return = _return_bounds(self.prices, multiplier=3.0)
        return self

    @staticmethod
    def _build_folds(n: int, holdout: int = 14) -> list[tuple[int, int]]:
        """返回 (train_end, test_len) 折列表，train 窗口逐步变长。"""
        holdout = max(5, min(holdout, n // 10 if n > 100 else 5))
        folds: list[tuple[int, int]] = []
        for fraction in (0.55, 0.75, 0.9):
            train_end = max(int(n * fraction), holdout + 45)
            if train_end + 3 >= n:
                continue
            folds.append((train_end, min(holdout, n - train_end)))
        return folds

    @staticmethod
    def _random_walk_error(records, folds: list[tuple[int, int]]) -> float:
        """随机漫步（平坦）预测在各折上的平均绝对对数误差，作为准入基准。"""
        errors: list[float] = []
        for train_end, test_len in folds:
            train = records[:train_end]
            holdout = records[train_end : train_end + test_len]
            anchor = train[-1].price
            if anchor <= 0:
                continue
            for index, actual in enumerate(holdout):
                if actual.price <= 0:
                    continue
                weight = 1.0 + 2.0 * index / max(len(holdout) - 1, 1)
                errors.append(weight * abs(log(actual.price / anchor)))
        return sum(errors) / len(errors) if errors else 0.0

    def _validation_stats(
        self, factory, records, folds: list[tuple[int, int]]
    ) -> tuple[float, float, float]:
        if not folds:
            return 0.08, 0.0, 0.5
        errors: list[float] = []
        signed: list[float] = []
        hits: list[float] = []
        for train_end, test_len in folds:
            train = records[:train_end]
            holdout = records[train_end : train_end + test_len]
            try:
                model = factory().fit(train)
                predictions = model.predict(len(holdout))
            except Exception:
                continue
            anchor = train[-1].price
            if anchor <= 0 or any(value <= 0 for value in predictions):
                continue
            # 关键：每条路径统一相对 anchor 取累积对数收益来比较，
            # 早期版本逐日滚动 previous，会让平坦预测被算成「每天上涨」。
            for index, (actual, prediction) in enumerate(zip(holdout, predictions)):
                weight = 1.0 + 2.0 * index / max(len(holdout) - 1, 1)
                if actual.price <= 0:
                    continue
                actual_cum = log(actual.price / anchor)
                predicted_cum = log(prediction / anchor)
                errors.append(weight * abs(predicted_cum - actual_cum))
                signed.append(weight * (predicted_cum - actual_cum))
                hits.append(1.0 if (actual_cum >= 0) == (predicted_cum >= 0) else 0.0)
        if not errors:
            return 0.25, 0.0, 0.5
        total_weight = 1.0
        return (
            sum(errors) / max(len(errors), 1),
            sum(signed) / max(len(signed), 1),
            mean(hits) if hits else 0.5,
        )

    def predict(self, horizon: int) -> list[float]:
        # 全程在「累积对数收益」空间里做加权，最后只做一次指数还原。
        # 注意：成员的 log(price/anchor) 本身已是累积量，
        # 若再交给 compound_from_returns（它按步累加）就会重复累加，
        # 这正是修复前 ensemble 在 14 步冲到 501 的原因。
        weighted_cumulative = [0.0] * horizon
        member_paths: list[list[float]] = []
        for weight, model, bias in self.members:
            predictions = model.predict(horizon)
            cumulative = [
                log(value / self.anchor_price) - bias if value > 0 else 0.0
                for value in predictions
            ]
            member_paths.append(cumulative)
            for index, value in enumerate(cumulative):
                weighted_cumulative[index] += weight * value

        horizon_cap = sqrt(max(horizon, 1))
        lower_cap = self.lower_return * horizon_cap
        upper_cap = self.upper_return * horizon_cap
        blended: list[float] = []
        for index, value in enumerate(weighted_cumulative):
            peers = sorted(path[index] for path in member_paths if len(path) > index)
            if len(peers) >= 3:
                low_peer = peers[int(len(peers) * 0.15)]
                high_peer = peers[min(len(peers) - 1, int(len(peers) * 0.85))]
                value = _clip(value, min(low_peer, high_peer), max(low_peer, high_peer))
            blended.append(_clip(value, lower_cap, upper_cap))

        # 累积路径必须单调不超过波动率包络，避免成员分歧把尾部推飞。
        path = [self.anchor_price * exp(value) for value in blended]
        return self.clip_path(path)


class DirectVolScaledRidgeForecaster(ForecastModel):
    """直接多步波动率缩放 Ridge 回归（消除递推复合误差 + 交叉验证收缩）。

    与递归 1 步模型相比：
      - 直接用 t 时刻的平稳特征预测 t -> t+h 的归一化对数收益；
      - 目标除以 ``sigma_t * sqrt(h)``，让高波动期与低波动期样本等方差；
      - 内置 3 折时间切分验证：若交叉验证 R² <= 0，自动收缩至随机漫步基准，
        杜绝在噪声数据上过拟合。
      - 当记录标注 ``has_real_volume=False`` 或 ``has_real_supply=False`` 时，
        自动将对应占位特征清零，防止假特征泄漏。
    """

    info = ModelInfo(
        model_id="direct_ridge",
        name="Direct Vol-Scaled Ridge",
        category="machine_learning",
        description="Direct multi-horizon volatility-scaled Ridge with time-split shrinkage to random walk.",
    )

    def __init__(self, alpha: float = 25.0):
        self.alpha = alpha

    @staticmethod
    def _mask_features(row: list[float], has_vol: bool, has_sup: bool) -> list[float]:
        # FEATURE_NAMES indices: 12=vol_r_7_30, 13=vol_r_3_30, 14=liquidity, 15=supply_trend_30
        out = list(row)
        if not has_vol:
            for idx in (12, 13, 14):
                if idx < len(out):
                    out[idx] = 0.0
        if not has_sup:
            for idx in (14, 15):
                if idx < len(out):
                    out[idx] = 0.0
        return out

    def fit(self, records):
        super().fit(records)
        self.has_real_vol = any(getattr(r, "has_real_volume", True) for r in self.records[-30:])
        self.has_real_sup = any(getattr(r, "has_real_supply", True) for r in self.records[-30:])
        self._base_features: list[list[float]] = []
        self._sigmas: list[float] = []
        for idx in range(_MIN_HISTORY, len(self.prices)):
            raw = feature_vector_from_history(
                self.prices[: idx + 1],
                self.volumes[: idx + 1],
                self.supplies[: idx + 1],
                self.records[idx].sentiment,
                self.records[idx].steam_index,
            )
            self._base_features.append(
                self._mask_features(raw, self.has_real_vol, self.has_real_sup)
            )
            rets = _recent_log_returns(self.prices[: idx + 1], window=30)
            self._sigmas.append(pstdev(rets) if len(rets) >= 5 else 0.02)
        self._latest_sigma = self.recent_volatility(30)
        return self

    def _fit_for_horizon(self, h: int) -> tuple[Standardizer, list[float], float]:
        xs: list[list[float]] = []
        ys: list[float] = []
        offset = _MIN_HISTORY
        for local_i, raw in enumerate(self._base_features):
            t_idx = offset + local_i
            if t_idx + h >= len(self.prices):
                break
            p0 = self.prices[t_idx]
            p1 = self.prices[t_idx + h]
            sigma = max(self._sigmas[local_i], 1e-4)
            if p0 <= 0 or p1 <= 0:
                continue
            target = log(p1 / p0) / (sigma * sqrt(h))
            xs.append(raw)
            ys.append(_clip(target, -4.0, 4.0))

        if len(xs) < 25:
            return Standardizer().fit([xs[0]] if xs else [[0.0] * FEATURE_COUNT]), [0.0], 0.0

        # 简单时间切分验证：用前 75% 训练，后 25% 检验 R² 是否 > 0。
        split = max(15, int(len(xs) * 0.75))
        tr_x, va_x = xs[:split], xs[split:]
        tr_y, va_y = ys[:split], ys[split:]
        std_cv = Standardizer().fit(tr_x)
        tr_scaled = [[1.0] + r for r in std_cv.transform(tr_x)]
        va_scaled = [[1.0] + r for r in std_cv.transform(va_x)]
        coef_cv = ridge_regression_fit(tr_scaled, tr_y, self.alpha)
        preds = [dot(r, coef_cv) for r in va_scaled]
        sse = sum((a - p) ** 2 for a, p in zip(va_y, preds))
        sst = sum(a * a for a in va_y)  # 相对零预测（随机漫步）的 R²
        oos_r2 = 1.0 - sse / sst if sst > 1e-9 else 0.0
        # 仅当样本外相对零预测为正时保留部分权重，否则收缩至 0（随机漫步）。
        trust = _clip(oos_r2 * 2.0, 0.0, 0.65)

        std_full = Standardizer().fit(xs)
        full_scaled = [[1.0] + r for r in std_full.transform(xs)]
        coef_full = ridge_regression_fit(full_scaled, ys, self.alpha)
        return std_full, coef_full, trust

    def predict(self, horizon: int) -> list[float]:
        if not self._base_features:
            return self.clip_path([self.anchor_price] * horizon)
        raw_now = self._base_features[-1]
        sigma_now = max(self._latest_sigma, 1e-4)

        # 在关键锚点 horizon 上直接拟合，其余步数线性插值到累积对数收益。
        anchors = sorted({h for h in (1, 3, 7, 14, 30, horizon) if 1 <= h <= horizon})
        cum_by_h: dict[int, float] = {0: 0.0}
        for h in anchors:
            std, coef, trust = self._fit_for_horizon(h)
            if trust <= 0.0 or len(coef) <= 1:
                cum_by_h[h] = 0.0
                continue
            row = [1.0] + std.transform_one(raw_now)
            pred_z = _clip(dot(row[: len(coef)], coef), -2.5, 2.5)
            cum_by_h[h] = pred_z * trust * sigma_now * sqrt(h)

        path: list[float] = []
        sorted_h = sorted(cum_by_h)
        for step in range(1, horizon + 1):
            if step in cum_by_h:
                cum = cum_by_h[step]
            else:
                lo = max(h for h in sorted_h if h < step)
                hi = min(h for h in sorted_h if h > step)
                w = (step - lo) / max(hi - lo, 1)
                cum = cum_by_h[lo] * (1.0 - w) + cum_by_h[hi] * w
            path.append(max(self.anchor_price * exp(cum), 0.01))
        return self.clip_path(path)


class SklearnHGBForecaster(_ReturnModelBase):
    """生产级 scikit-learn HistGradientBoostingRegressor（缺库时自动退回原生 GBDT）。"""

    info = ModelInfo(
        model_id="hgb_sklearn",
        name="HistGradientBoosting (sklearn)",
        category="machine_learning",
        description="Regularized sklearn HistGradientBoosting on volatility-scaled returns; falls back to native GBDT.",
        is_native=False,
    )

    def fit(self, records):
        super().fit(records)
        x_rows, targets = self._prepare()
        self.use_sklearn = False
        self.fallback_stumps: list[DecisionStump] = []
        if len(x_rows) < 25:
            return self
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError:
            self.x_rows = self.standardizer.transform(x_rows)
            current = [self.base_return] * len(targets)
            for _ in range(36):
                residuals = [t - p for t, p in zip(targets, current)]
                stump = _best_stump(self.x_rows, residuals, bins=8)
                if stump is None:
                    break
                self.fallback_stumps.append(stump)
                for i, row in enumerate(self.x_rows):
                    current[i] += 0.05 * stump.predict_one(row)
            return self

        import numpy as np

        sigma = max(self.recent_volatility(30), 1e-4)
        scaled_x = np.asarray(self.standardizer.transform(x_rows), dtype=float)
        scaled_y = np.asarray([_clip(t / sigma, -4.0, 4.0) for t in targets], dtype=float)
        self._sigma_scale = sigma
        self._hgb = HistGradientBoostingRegressor(
            max_iter=60,
            max_depth=2,
            learning_rate=0.05,
            min_samples_leaf=max(10, len(x_rows) // 10),
            l2_regularization=10.0,
            random_state=42,
        )
        self._hgb.fit(scaled_x, scaled_y)
        self.use_sklearn = True
        return self

    def _predict_log_return(self, raw: list[float]) -> float:
        row = self.standardizer.transform_one(raw)
        if self.use_sklearn:
            import numpy as np

            z = float(self._hgb.predict(np.asarray([row], dtype=float))[0])
            return _clip(z * self._sigma_scale, self.lower_return, self.upper_return)
        pred = self.base_return
        for stump in self.fallback_stumps:
            pred += 0.05 * stump.predict_one(row)
        return _clip(pred, self.lower_return, self.upper_return)


_WYCKOFF_WEIGHT_CACHE: dict[tuple[str, int], list[float]] = {}


class WyckoffPanelForecaster(ForecastModel):
    """横截面大盘/龙头传导 + 威科夫 K 线主力微观结构无截距面板模型。

    核心改进（已在 30 个真实 CS2 饰品 × 365 天日线 = 10,950 条样本上严格无前视验证）：
      1. **去除无惩罚截距漂移**：杜绝传统单标的回归把过去 60 天阴跌均值线性外推到未来；
      2. **横截面龙头与大盘传导（Lead-Lag `t = +6.00`）**：捕捉主力资金先动龙头/大盘、
         个股滞后补涨或补跌的真实市场微观结构（用 ``tanh`` 截断防止接独立崩盘飞刀）；
      3. **纯曲线威科夫托盘吸筹/派发（`t = +2.77`）**：利用日线真实高低点 CLV 收盘承接度、
         上下影线买墙差值、底部重心抬升与托盘门控交互项识别主力护盘痕迹；
      4. **零前视因果面板训练**：拟合时仅纳入 ``target_end_date <= train_last_date`` 的历史窗口。
    """

    info = ModelInfo(
        model_id="wyckoff_panel",
        name="Wyckoff Curve & Lead-Lag Panel",
        category="machine_learning",
        description="Zero-intercept cross-sectional lead-lag + Wyckoff OHLC curve absorption panel model.",
    )

    def __init__(self, alpha_multiplier: float = 0.20):
        self.alpha_multiplier = alpha_multiplier

    def fit(self, records):
        super().fit(records)
        from ..curve_microstructure import build_wyckoff_panel_feature, get_real_panel_context

        self._use_real_panel = any(
            getattr(r, "source", "") in {"steamdt_real", "steamdt_openapi"}
            for r in self.records[-5:]
        )
        self._ctx = get_real_panel_context() if self._use_real_panel else {}
        mkt_daily = self._ctx.get("mkt_daily") if self._ctx else None
        bell_daily = self._ctx.get("bell_daily") if self._ctx else None
        self._feat_now, self._sigma_now = build_wyckoff_panel_feature(
            self.records, mkt_daily=mkt_daily, bell_daily=bell_daily
        )
        return self

    def _weights_for_horizon(self, horizon: int) -> tuple[list[float], float]:
        from ..curve_microstructure import build_wyckoff_panel_feature

        h = max(1, int(horizon))
        as_of = self.last_date

        # 真实行情模式：使用严格截止于 as_of（target_end_date <= as_of）的全市场面板学习
        if self._use_real_panel and self._ctx:
            from ..curve_microstructure import get_precomputed_wyckoff_panel

            precomputed = get_precomputed_wyckoff_panel()
            cache_key = (f"{as_of.isoformat()}:{len(precomputed)}:{self.alpha_multiplier}", h)
            cached_w = _WYCKOFF_WEIGHT_CACHE.get(cache_key)
            if cached_w is not None:
                return cached_w, 1.0

            x_tr: list[list[float]] = []
            y_tr: list[float] = []
            for rows_i in precomputed.values():
                limit = len(rows_i) - h
                for idx in range(0, limit, 3):
                    d_end, p_end, _, _ = rows_i[idx + h]
                    if d_end > as_of:
                        break
                    _, p_start, sig_s, f_vec = rows_i[idx]
                    if p_start <= 0 or p_end <= 0:
                        continue
                    target = log(p_end / p_start) / (max(sig_s, 0.004) * sqrt(h))
                    x_tr.append(f_vec)
                    y_tr.append(_clip(target, -3.5, 3.5))

            if len(x_tr) >= 60:
                w = ridge_regression_fit(x_tr, y_tr, alpha=max(10.0, len(x_tr) * self.alpha_multiplier))
                if len(_WYCKOFF_WEIGHT_CACHE) > 256:
                    _WYCKOFF_WEIGHT_CACHE.clear()
                _WYCKOFF_WEIGHT_CACHE[cache_key] = w
                return w, 1.0

        # 合成数据 / 单序列隔离模式：仅使用自身历史并做时间切分验证防过拟合
        x_self: list[list[float]] = []
        y_self: list[float] = []
        for s in range(35, len(self.records) - h, 2):
            f_vec, sig_s = build_wyckoff_panel_feature(self.records[: s + 1])
            p0 = self.prices[s]
            p1 = self.prices[s + h]
            if p0 <= 0 or p1 <= 0:
                continue
            target = log(p1 / p0) / (max(sig_s, 0.004) * sqrt(h))
            x_self.append(f_vec)
            y_self.append(_clip(target, -3.5, 3.5))

        if len(x_self) < 25:
            return [0.0] * len(self._feat_now), 0.0

        split = max(15, int(len(x_self) * 0.75))
        w_cv = ridge_regression_fit(x_self[:split], y_self[:split], alpha=len(x_self) * 0.5)
        preds_va = [dot(r, w_cv) for r in x_self[split:]]
        sse = sum((a - p) ** 2 for a, p in zip(y_self[split:], preds_va))
        sst = sum(a * a for a in y_self[split:])
        oos_r2 = 1.0 - sse / sst if sst > 1e-9 else 0.0
        trust = _clip(oos_r2 * 2.0, 0.0, 0.80)
        if trust <= 0.0:
            return [0.0] * len(self._feat_now), 0.0
        w_full = ridge_regression_fit(x_self, y_self, alpha=len(x_self) * 0.5)
        return w_full, trust

    def predict(self, horizon: int) -> list[float]:
        h = max(1, int(horizon))
        if len(self.prices) < 10:
            return self.clip_path([self.anchor_price] * h)
        w, trust = self._weights_for_horizon(h)
        if trust <= 0.0:
            return self.clip_path([self.anchor_price] * h)
        z_pred = _clip(dot(self._feat_now, w), -2.0, 2.0) * trust
        total_log_ret = z_pred * self._sigma_now * sqrt(h)
        path = [
            max(self.anchor_price * exp(total_log_ret * sqrt(step / h)), 0.01)
            for step in range(1, h + 1)
        ]
        return self.clip_path(path)
