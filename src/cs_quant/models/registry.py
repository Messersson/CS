from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Callable

from .base import ForecastModel
from .curve_v2 import (
    AlphaV3CurveForecaster,
    AnalogP50Forecaster,
    EliteBlendForecaster,
    QuantileDirectL1Forecaster,
)
from .ml import (
    DirectVolScaledRidgeForecaster,
    WyckoffPanelForecaster,
)
from .statistical import NaiveForecaster


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable[[], ForecastModel]
    production_package: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # 精英 7 模型核心注册表（已累计永久删除 20 个垫底/假冒/过慢/冗余旧模型：
    #   prophet, theta, ma, return_stack, ridge, kalman, svr, ets, lstm, garch,
    #   knn, extra_trees, random_forest, xgboost/lightgbm旧树桩, hgb_sklearn,
    #   ou_reversion, softmax_analog, huber_direct, arima, mean_reversion, 旧ensemble）
    "wyckoff_panel": ModelSpec(WyckoffPanelForecaster),
    "elite_blend": ModelSpec(EliteBlendForecaster),
    "analog_p50": ModelSpec(AnalogP50Forecaster),
    "quantile_direct_l1": ModelSpec(QuantileDirectL1Forecaster, "scikit-learn"),
    "alpha_v3_curve": ModelSpec(AlphaV3CurveForecaster),
    "direct_ridge": ModelSpec(DirectVolScaledRidgeForecaster),
    "naive": ModelSpec(NaiveForecaster),
}


MODEL_ROLES = {
    "wyckoff_panel": "量价承接与板块联动（120折命中 70.0%，MAPE 3.66%）",
    "elite_blend": "王牌三合一融合（Wyckoff + Analog P50 + Quantile L1）",
    "analog_p50": "相似历史形态 P50 真实路径（命中 61.3%，MAPE 3.72%，0.36s）",
    "quantile_direct_l1": "Alpha158 K3 直接多步 L1 中位数回归（命中 60.0%，抗插针）",
    "alpha_v3_curve": "Hybrid 50/50 全球曲线投影（Tree60+Qlib神经 IC=0.2455，自动回退 v3）",
    "direct_ridge": "多周期岭回归（命中 58.0%）",
    "naive": "不变价基准（MAPE 3.81%）",
}

PACKAGE_IMPORTS = {
    "scikit-learn": "sklearn",
}


def model_ids() -> list[str]:
    return list(MODEL_REGISTRY)


def create_model(model_id: str) -> ForecastModel:
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model id: {model_id}")
    return MODEL_REGISTRY[model_id].factory()


def describe_models() -> list[dict[str, object]]:
    models: list[dict[str, object]] = []
    for model_id, spec in MODEL_REGISTRY.items():
        info = spec.factory().info
        row = asdict(info)
        row["model_id"] = model_id
        row["decision_role"] = MODEL_ROLES[model_id]
        row["implementation"] = spec.factory.__name__
        row["production_package"] = spec.production_package
        package_name = PACKAGE_IMPORTS.get(spec.production_package or "")
        row["production_package_installed"] = (
            importlib.util.find_spec(package_name) is not None if package_name else True
        )
        row["runtime"] = "native" if info.is_native else "external"
        models.append(row)
    return models
