from __future__ import annotations

from statistics import mean, pstdev

from ..math_utils import dot, ridge_regression_fit
from .base import ForecastModel, ModelInfo


class NaiveForecaster(ForecastModel):
    info = ModelInfo(
        model_id="naive",
        name="Naive Last Price",
        category="baseline",
        description="Random-walk baseline: tomorrow equals the latest observed market price.",
    )

    def predict(self, horizon: int) -> list[float]:
        return self.clip_path([self.anchor_price] * horizon)


class MovingAverageForecaster(ForecastModel):
    info = ModelInfo(
        model_id="ma",
        name="Moving Average",
        category="statistical",
        description="Rolling mean model for stable, low-noise skin prices.",
    )

    def __init__(self, window: int | None = None):
        self.window = window

    def fit(self, records):
        super().fit(records)
        if self.window is not None:
            self.selected_window = max(2, int(self.window))
            return self

        validation = min(21, max(7, len(self.prices) // 8))
        if len(self.prices) <= validation + 30:
            self.selected_window = 14
            return self
        train = self.prices[:-validation]
        actual = self.prices[-validation:]
        candidates = (3, 5, 7, 10, 14, 21, 30)
        best: tuple[float, int] | None = None
        for candidate in candidates:
            history = train[:]
            predictions: list[float] = []
            for _ in actual:
                prediction = mean(history[-candidate:])
                predictions.append(prediction)
                history.append(prediction)
            weighted_error = 0.0
            total_weight = 0.0
            for index, (observed, prediction) in enumerate(zip(actual, predictions)):
                weight = 1.0 + 2.0 * index / max(len(actual) - 1, 1)
                weighted_error += weight * abs(observed - prediction) / max(abs(observed), 0.01)
                total_weight += weight
            score = weighted_error / total_weight
            if best is None or score < best[0]:
                best = (score, candidate)
        self.selected_window = best[1] if best else 14
        return self

    def predict(self, horizon: int) -> list[float]:
        history = self.prices[:]
        predictions: list[float] = []
        for _ in range(horizon):
            prediction = mean(history[-self.selected_window :])
            predictions.append(prediction)
            history.append(prediction)
        return self.clip_path(predictions)


class ETSForecaster(ForecastModel):
    info = ModelInfo(
        model_id="ets",
        name="ETS / Holt Trend",
        category="statistical",
        description="Exponential smoothing with a local trend component.",
    )

    def __init__(self, alpha: float = 0.38, beta: float = 0.16):
        self.alpha = alpha
        self.beta = beta

    def fit(self, records):
        super().fit(records)
        if len(self.prices) < 2:
            self.level = self.prices[-1]
            self.trend = 0.0
            return self

        self.level = self.prices[0]
        self.trend = self.prices[1] - self.prices[0]
        for price in self.prices[1:]:
            previous_level = self.level
            self.level = self.alpha * price + (1 - self.alpha) * (self.level + self.trend)
            self.trend = self.beta * (self.level - previous_level) + (1 - self.beta) * self.trend
        return self

    def predict(self, horizon: int) -> list[float]:
        # Holt 线性趋势长期外推会失控，这里做 0.98 的几何阻尼。
        predictions = [
            max(self.level + self.trend * sum(0.98**k for k in range(step)), 0.01)
            for step in range(1, horizon + 1)
        ]
        return self.clip_path(predictions)


class ARIMAForecaster(ForecastModel):
    info = ModelInfo(
        model_id="arima",
        name="ARIMA",
        category="statistical",
        description="Native ARIMA(p,1,0)-style model on differenced prices.",
    )

    def __init__(self, order: int = 5, ridge_alpha: float = 0.5):
        self.order = order
        self.ridge_alpha = ridge_alpha

    def fit(self, records):
        super().fit(records)
        self.diffs = [
            self.prices[index] - self.prices[index - 1] for index in range(1, len(self.prices))
        ]
        p = min(self.order, max(1, len(self.diffs) // 4))
        self.used_order = p
        rows: list[list[float]] = []
        targets: list[float] = []
        for index in range(p, len(self.diffs)):
            rows.append([1.0] + [self.diffs[index - lag] for lag in range(1, p + 1)])
            targets.append(self.diffs[index])
        if len(rows) >= p + 2:
            self.coefficients = ridge_regression_fit(rows, targets, self.ridge_alpha)
        else:
            self.coefficients = [mean(self.diffs[-p:]) if self.diffs else 0.0] + [0.0] * p
        return self

    def predict(self, horizon: int) -> list[float]:
        diffs = self.diffs[:]
        price = self.prices[-1]
        predictions: list[float] = []
        for _ in range(horizon):
            p = self.used_order
            features = [1.0] + [diffs[-lag] if len(diffs) >= lag else 0.0 for lag in range(1, p + 1)]
            diff = dot(features, self.coefficients[: len(features)])
            price = max(price + diff, 0.01)
            predictions.append(price)
            diffs.append(diff)
        return self.clip_path(predictions)


class ProphetStyleForecaster(ForecastModel):
    info = ModelInfo(
        model_id="prophet",
        name="Prophet Style",
        category="statistical",
        description="Trend plus weekly/monthly seasonality, compatible with Prophet-style workflows.",
    )

    def fit(self, records):
        super().fit(records)
        rows: list[list[float]] = []
        targets: list[float] = []
        for index, price in enumerate(self.prices):
            day = float(index)
            weekly = 2 * 3.141592653589793 * day / 7
            monthly = 2 * 3.141592653589793 * day / 30
            rows.append(
                [
                    1.0,
                    day,
                    day * day / max(len(self.prices), 1),
                    __import__("math").sin(weekly),
                    __import__("math").cos(weekly),
                    __import__("math").sin(monthly),
                    __import__("math").cos(monthly),
                ]
            )
            targets.append(price)
        self.coefficients = ridge_regression_fit(rows, targets, alpha=0.1)
        return self

    def predict(self, horizon: int) -> list[float]:
        import math

        predictions: list[float] = []
        n = len(self.prices)
        for step in range(1, horizon + 1):
            day = float(n - 1 + step)
            weekly = 2 * math.pi * day / 7
            monthly = 2 * math.pi * day / 30
            features = [
                1.0,
                day,
                day * day / max(n, 1),
                math.sin(weekly),
                math.cos(weekly),
                math.sin(monthly),
                math.cos(monthly),
            ]
            predictions.append(max(dot(features, self.coefficients), 0.01))
        return self.clip_path(predictions)


class KalmanTrendForecaster(ForecastModel):
    info = ModelInfo(
        model_id="kalman",
        name="Kalman Trend Filter",
        category="statistical",
        description="Local-level Kalman filter with trend state for noisy market prices.",
    )

    def fit(self, records):
        super().fit(records)
        if len(self.prices) < 2:
            self.level = self.prices[-1]
            self.trend = 0.0
            return self

        level = self.prices[0]
        trend = self.prices[1] - self.prices[0]
        p00, p01, p10, p11 = 1.0, 0.0, 0.0, 1.0
        returns = [
            (self.prices[index] - self.prices[index - 1]) / self.prices[index - 1]
            for index in range(1, len(self.prices))
            if self.prices[index - 1]
        ]
        q = max((pstdev(returns[-60:]) if len(returns) > 2 else 0.02) * self.prices[-1], 0.5)
        r = q * 2.8

        for price in self.prices[1:]:
            level_pred = level + trend
            trend_pred = trend
            pp00 = p00 + p01 + p10 + p11 + q
            pp01 = p01 + p11
            pp10 = p10 + p11
            pp11 = p11 + q * 0.12

            innovation = price - level_pred
            innovation_var = pp00 + r
            k0 = pp00 / innovation_var
            k1 = pp10 / innovation_var
            level = level_pred + k0 * innovation
            trend = trend_pred + k1 * innovation
            p00 = (1 - k0) * pp00
            p01 = (1 - k0) * pp01
            p10 = pp10 - k1 * pp00
            p11 = pp11 - k1 * pp01

        self.level = level
        self.trend = trend
        return self

    def predict(self, horizon: int) -> list[float]:
        predictions = [
            max(self.level + self.trend * sum(0.97**k for k in range(step)), 0.01)
            for step in range(1, horizon + 1)
        ]
        return self.clip_path(predictions)


class GARCHRiskForecaster(ForecastModel):
    info = ModelInfo(
        model_id="garch",
        name="GARCH Risk Adjusted",
        category="statistical",
        description="GARCH-style volatility forecast with momentum-adjusted expected returns.",
    )

    def fit(self, records):
        super().fit(records)
        self.returns = [
            (self.prices[index] - self.prices[index - 1]) / self.prices[index - 1]
            for index in range(1, len(self.prices))
            if self.prices[index - 1]
        ]
        if not self.returns:
            self.mu = 0.0
            self.variance = 0.0004
            return self
        recent = self.returns[-90:]
        self.mu = 0.65 * mean(recent[-20:]) + 0.35 * mean(recent)
        variance = (pstdev(recent) if len(recent) > 2 else 0.02) ** 2
        omega = variance * 0.05
        alpha = 0.14
        beta = 0.82
        for value in recent:
            variance = omega + alpha * (value - self.mu) ** 2 + beta * variance
        self.variance = max(variance, 1e-6)
        return self

    def predict(self, horizon: int) -> list[float]:
        price = self.prices[-1]
        variance = self.variance
        predictions: list[float] = []
        for step in range(1, horizon + 1):
            sigma = variance**0.5
            risk_penalty = 0.15 * sigma * (step / max(horizon, 1)) ** 0.5
            expected_return = max(min(self.mu - risk_penalty, sigma * 1.25), -sigma * 1.25)
            price = max(price * (1 + expected_return), 0.01)
            predictions.append(price)
            variance = max(variance * 0.92 + (expected_return - self.mu) ** 2 * 0.08, 1e-6)
        return self.clip_path(predictions)


class ThetaForecaster(ForecastModel):
    info = ModelInfo(
        model_id="theta",
        name="Theta Forecast",
        category="statistical",
        description="Theta-style decomposition blending long-run drift with short-run smoothing.",
    )

    def fit(self, records):
        super().fit(records)
        n = len(self.prices)
        if n < 3:
            self.level = self.prices[-1]
            self.trend = 0.0
            return self
        rows = [[1.0, float(index)] for index in range(n)]
        self.trend_coefficients = ridge_regression_fit(rows, self.prices, alpha=0.01)
        self.level = self.prices[0]
        alpha = 0.28
        for price in self.prices[1:]:
            self.level = alpha * price + (1 - alpha) * self.level
        self.trend = self.trend_coefficients[1]
        return self

    def predict(self, horizon: int) -> list[float]:
        baseline_index = len(self.prices) - 1
        predictions: list[float] = []
        for step in range(1, horizon + 1):
            trend_line = self.trend_coefficients[0] + self.trend_coefficients[1] * (
                baseline_index + step
            )
            theta_line = self.level + self.trend * step
            predictions.append(max(0.5 * trend_line + 0.5 * theta_line, 0.01))
        return self.clip_path(predictions)


class MeanReversionForecaster(ForecastModel):
    """收益均值回归（AR(1) on log returns）。

    用途：饰品盘口价格是「买价/卖价交替成交」的混合体，单日收益可能存在
    一阶负自相关（bid-ask bounce）。若真实数据存在这种结构，顺势类模型
    （ARIMA/ETS/MA）会系统性失效，而 AR(1) 能吃到这部分回吐。

    重要提醒：本模型只在 φ 显著为负时启用（t 统计量门槛），
    否则退化为随机漫步。这可以避免在真随机序列上硬拟合出假的均值回归——
    本项目早期样例数据因生成方式缺陷恰好带有 -0.5 的自相关，
    一度让该模型「看起来」非常准，那其实是数据的假象。
    """

    info = ModelInfo(
        model_id="mean_reversion",
        name="Mean Reversion AR(1)",
        category="statistical",
        description="AR(1) on log returns capturing bid-ask bounce; disabled unless φ is significantly negative.",
    )

    def __init__(self, min_t_stat: float = 2.58, phi_cap: float = 0.9):
        # 用 2.58（约 1% 显著水平）而不是 1.96，
        # 因为这里是在多个模型间挑「看起来最好」的那个，
        # 更严的门槛能显著降低数据挖掘带来的假阳性。
        self.min_t_stat = min_t_stat
        self.phi_cap = phi_cap

    def fit(self, records):
        super().fit(records)
        returns = self.log_returns()
        if len(returns) < 10:
            self.phi = 0.0
            self.intercept = 0.0
            self.last_return = returns[-1] if returns else 0.0
            self.enabled = False
            return self

        lagged = returns[:-1]
        following = returns[1:]
        n = len(lagged)
        mean_lagged = mean(lagged)
        mean_following = mean(following)
        sxx = sum((value - mean_lagged) ** 2 for value in lagged)
        sxy = sum(
            (a - mean_lagged) * (b - mean_following) for a, b in zip(lagged, following)
        )
        phi = sxy / sxx if sxx > 1e-12 else 0.0
        phi = max(-self.phi_cap, min(self.phi_cap, phi))
        intercept = mean_following - phi * mean_lagged

        # φ 的标准误与 t 统计量，用于判断均值回归是否真实存在。
        residuals = [
            b - (intercept + phi * a) for a, b in zip(lagged, following)
        ]
        dof = max(1, n - 2)
        residual_var = sum(value**2 for value in residuals) / dof
        se_phi = (residual_var / sxx) ** 0.5 if sxx > 1e-12 else float("inf")
        t_stat = phi / se_phi if se_phi and se_phi != float("inf") else 0.0

        self.phi = phi
        self.intercept = intercept
        self.t_stat = t_stat
        self.last_return = returns[-1]
        # 只有显著为负（真正均值回归）或显著偏离 0 才启用。
        self.enabled = abs(t_stat) >= self.min_t_stat and phi < 0
        return self

    def predict(self, horizon: int) -> list[float]:
        if not getattr(self, "enabled", False):
            return self.clip_path([self.anchor_price] * horizon)

        # φ^k 快速衰减：均值回归只在最初几步有信息量，
        # 继续外推会变成「以为会一直反向」，实际是一条错误的趋势。
        # 注意 compound_from_returns 内部会自行累加，这里必须放「每步收益」，
        # 放累积值会导致重复累加（早期版本因此把路径压低了 3%）。
        expected: list[float] = []
        current = self.last_return
        for step in range(1, horizon + 1):
            current = self.intercept + self.phi * current
            expected.append(current)
            if abs(current) < 1e-6:
                break
        while len(expected) < horizon:
            expected.append(0.0)

        return self.clip_path(self.compound_from_returns(expected))
