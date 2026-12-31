from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Callable

from .base import ForecastModel
from .ml import (
    DirectVolScaledRidgeForecaster,
    EnsembleForecaster,
    SklearnHGBForecaster,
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
    # 精简保留实测最优的 7 个真实单品模型；
    # 已永久删除 15 个垫底/假冒/低效旧模型：
    #   第一批：prophet (11.14%), theta (10.95%), ma (9.73%), return_stack (6.27%), ridge (6.12%)
    #   第二批：kalman (5.79%), svr (5.34%), ets (5.13%), lstm (假), garch (波动模型),
    #           knn (4.41%), random_forest (14s), extra_trees (11s), xgboost/lightgbm 旧树桩 (31s/45s)
    # 真正的原生 LightGBM / XGBoost / CatBoost / ExtraTrees / MLP / Huber 请使用 Alpha Engine v3 (panel_ml / alpha_engine_v3)
    "naive": ModelSpec(NaiveForecaster),
    "arima": ModelSpec(ARIMAForecaster, "statsmodels"),
    "mean_reversion": ModelSpec(MeanReversionForecaster, "statsmodels"),
    "direct_ridge": ModelSpec(DirectVolScaledRidgeForecaster),
    "wyckoff_panel": ModelSpec(WyckoffPanelForecaster),
    "hgb_sklearn": ModelSpec(SklearnHGBForecaster, "scikit-learn"),
    "ensemble": ModelSpec(EnsembleForecaster),
}


MODEL_ROLES = {
    "naive": "不变价基线",
    "arima": "走势延续候选",
    "mean_reversion": "反转候选",
    "direct_ridge": "多周期收益候选：C 版回放",
    "wyckoff_panel": "量价承接与板块联动收益信号",
    "hgb_sklearn": "非线性收益回归",
    "ensemble": "价格预测融合，非托管 blend",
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
