from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from math import exp, log, sqrt
from statistics import mean, pstdev

from ..data import MarketRecord


@dataclass
class ForecastPoint:
    date: str
    price: float
    lower: float
    upper: float


@dataclass
class ModelInfo:
    model_id: str
    name: str
    category: str
    description: str
    is_native: bool = True


class ForecastModel:
    info = ModelInfo(
        model_id="base",
        name="Base model",
        category="base",
        description="Abstract base forecaster",
    )

    def fit(self, records: list[MarketRecord]) -> "ForecastModel":
        self.records = sorted(records, key=lambda record: record.date)
        self.prices = [record.price for record in self.records]
        self.volumes = [record.volume for record in self.records]
        self.supplies = [record.supply for record in self.records]
        self.last_date = self.records[-1].date
        self.last_sentiment = self.records[-1].sentiment
        self.last_steam_index = self.records[-1].steam_index
        # 所有多步路径都以「最后观测价」为锚点复利还原，
        # 避免把预测价格回填特征后产生指数级漂移。
        self.anchor_price = self.prices[-1] if self.prices else 1.0
        return self

    # ------------------------------------------------------------------
    # 预测接口
    # ------------------------------------------------------------------
    def predict(self, horizon: int) -> list[float]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # 波动率与置信区间
    # ------------------------------------------------------------------
    def log_returns(self, window: int | None = None) -> list[float]:
        prices = self.prices[-window:] if window else self.prices
        returns: list[float] = []
        for index in range(1, len(prices)):
            previous = prices[index - 1]
            current = prices[index]
            if previous > 0 and current > 0:
                returns.append(log(current / previous))
        return returns

    def recent_volatility(self, window: int = 30) -> float:
        """日频对数收益标准差，缺失时回退到 2%。"""
        returns = self.log_returns(window)
        if len(returns) < 3:
            return 0.02
        value = pstdev(returns)
        return value if value > 1e-5 else 0.02

    def residual_scale(self) -> float:
        """单步预测误差尺度（价格单位），用于画区间。"""
        if not self.prices:
            return 0.01
        return max(self.anchor_price * max(self.recent_volatility(), 0.015), 0.01)

    def envelope(self, horizon: int, sigma_multiplier: float = 2.8) -> tuple[float, float]:
        """基于波动率的合理价格包络，防止模型外推出荒谬路径。"""
        sigma = self.recent_volatility()
        span = min(0.55, max(0.03, sigma_multiplier * sigma * sqrt(max(horizon, 1))))
        return self.anchor_price * (1 - span), self.anchor_price * (1 + span)

    def clip_path(self, predictions: list[float]) -> list[float]:
        lower, upper = self.envelope(len(predictions))
        return [max(lower, min(upper, value)) for value in predictions]

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------
    def to_points(self, predictions: list[float]) -> list[ForecastPoint]:
        """把价格路径转成带日期的 ForecastPoint。

        注意：这里给出的 lower/upper 只是**基于波动率的粗略初值**，
        仅用于让 stand-alone 模型（例如单测、外部调用）有个可用的点对象。

        真正对外输出的区间由 `pipeline._stabilize_points` 用
        `calibration` 模块校准过的 k 重新覆盖——因为区间是否诚实
        必须用样本外残差的经验分布来定，而不是模型的波动率假设。
        概率上看，这里 1.65σ 的实际覆盖率只有 81%~85%，低于名义 90%。
        """
        sigma = self.recent_volatility()
        scale = max(self.anchor_price * sigma, 0.01)
        points: list[ForecastPoint] = []
        for index, price in enumerate(predictions, start=1):
            band = 1.65 * scale * sqrt(index)
            points.append(
                ForecastPoint(
                    date=(self.last_date + timedelta(days=index)).isoformat(),
                    price=round(max(price, 0.01), 2),
                    lower=round(max(price - band, 0.01), 2),
                    upper=round(max(price + band, 0.01), 2),
                )
            )
        return points

    def compound_from_returns(self, expected_returns: list[float]) -> list[float]:
        """把逐步对数收益复利还原成价格路径。"""
        path: list[float] = []
        cumulative = 0.0
        for value in expected_returns:
            cumulative += value
            path.append(max(self.anchor_price * exp(cumulative), 0.01))
        return path


def next_daily_dates(last_date: date, horizon: int) -> list[str]:
    return [(last_date + timedelta(days=index)).isoformat() for index in range(1, horizon + 1)]


def damped_path(expected_returns: list[float], decay: float = 0.9) -> list[float]:
    """收益预期按步数衰减，避免长 horizon 把短期信号线性外推。"""
    return [value * (decay**index) for index, value in enumerate(expected_returns)]


def shrunk_return(recent_returns: list[float], window: int = 20) -> float:
    return mean(recent_returns[-window:]) if recent_returns else 0.0
