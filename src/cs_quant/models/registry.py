from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Callable

from .base import ForecastModel
from .curve_v2 import (
    AlphaV3CurveForecaster,
    AnalogP50Forecaster,
    HuberDirectForecaster,
)
from .ml import (
    DirectVolScaledRidgeForecaster,
    EnsembleForecaster,
    WyckoffPanelForecaster,
)
from .statistical import (
    ARIMAForecaster,
    MeanReversionForecaster,
    NaiveForecaster,
)


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable[[], ForecastModel]
    production_package: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # 精英 8 模型注册表（经 120 折真实样本外实测淘汰 17 个低效/假冒/过慢旧模型：包括 hgb_sklearn 50.8%/37.8s 与 ou_reversion 35.8%）
    "wyckoff_panel": ModelSpec(WyckoffPanelForecaster),
    "analog_p50": ModelSpec(AnalogP50Forecaster),
    "alpha_v3_curve": ModelSpec(AlphaV3CurveForecaster),
    "huber_direct": ModelSpec(HuberDirectForecaster, "scikit-learn"),
    "direct_ridge": ModelSpec(DirectVolScaledRidgeForecaster),
    "ensemble": ModelSpec(EnsembleForecaster),
    "arima": ModelSpec(ARIMAForecaster, "statsmodels"),
    "mean_reversion": ModelSpec(MeanReversionForecaster, "statsmodels"),
    "naive": ModelSpec(NaiveForecaster),
}


MODEL_ROLES = {
    "wyckoff_panel": "量价承接与板块联动（120折命中 70.0%，MAPE 3.66%）",
    "analog_p50": "相似历史形态 P50 真实路径（命中 61.3%，MAPE 3.72%，极速 0.34s）",
    "alpha_v3_curve": "全市场 5 大家族 Alpha v3 曲线投影（IC=0.1809，严格无前视）",
    "huber_direct": "Alpha158 K3 直接多步抗厚尾 Huber（命中 54.2%，替代慢速 hgb_sklearn）",
    "direct_ridge": "多周期岭回归（命中 58.0%）",
    "ensemble": "单品价格融合（命中 63.3%）",
    "arima": "走势延续对照（120折命中 56.7%，0.10s）",
    "mean_reversion": "统计反转保守候选",
    "naive": "不变价基准（MAPE 3.81%）",
}

PACKAGE_IMPORTS = {
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels",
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
        row['decision_role'] = MODEL_ROLES[model_id]
        row['implementation'] = spec.factory.__name__
        row["production_package"] = spec.production_package
        package_name = PACKAGE_IMPORTS.get(spec.production_package or "")
        row["production_package_installed"] = (
            importlib.util.find_spec(package_name) is not None if package_name else True
        )
        row["runtime"] = "native" if info.is_native else "external"
        models.append(row)
    return models
