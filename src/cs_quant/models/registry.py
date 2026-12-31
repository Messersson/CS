from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass
from typing import Callable

from .base import ForecastModel
from .ml import (
    DirectVolScaledRidgeForecaster,
    EnsembleForecaster,
    ExtraTreesForecaster,
    GradientBoostingStumpForecaster,
    KNNPatternForecaster,
    LightGBMStyleForecaster,
    KernelSVRForecaster,
    RandomForestForecaster,
    SequenceMomentumForecaster,
    SklearnHGBForecaster,
    WyckoffPanelForecaster,
)
from .statistical import (
    ARIMAForecaster,
    ETSForecaster,
    GARCHRiskForecaster,
    KalmanTrendForecaster,
    MeanReversionForecaster,
    NaiveForecaster,
)


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable[[], ForecastModel]
    production_package: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # 已永久删除实测误差垫底的 5 个旧模型：prophet (11.14%), theta (10.95%), ma (9.73%), return_stack (6.27%), ridge (6.12%)
    "naive": ModelSpec(NaiveForecaster),
    "ets": ModelSpec(ETSForecaster, "statsmodels"),
    "arima": ModelSpec(ARIMAForecaster, "statsmodels"),
    "kalman": ModelSpec(KalmanTrendForecaster, "pykalman"),
    "garch": ModelSpec(GARCHRiskForecaster, "arch"),
    "mean_reversion": ModelSpec(MeanReversionForecaster, "statsmodels"),
    "direct_ridge": ModelSpec(DirectVolScaledRidgeForecaster),
    "wyckoff_panel": ModelSpec(WyckoffPanelForecaster),
    "hgb_sklearn": ModelSpec(SklearnHGBForecaster, "scikit-learn"),
    "knn": ModelSpec(KNNPatternForecaster, "scikit-learn"),
    "svr": ModelSpec(KernelSVRForecaster, "scikit-learn"),
    "random_forest": ModelSpec(RandomForestForecaster, "scikit-learn"),
    "extra_trees": ModelSpec(ExtraTreesForecaster, "scikit-learn"),
    "xgboost": ModelSpec(GradientBoostingStumpForecaster, "xgboost"),
    "lightgbm": ModelSpec(LightGBMStyleForecaster, "lightgbm"),
    "lstm": ModelSpec(SequenceMomentumForecaster, "tensorflow"),
    "ensemble": ModelSpec(EnsembleForecaster),
}


MODEL_ROLES = {
    'naive':'不变价基线', 'ets':'趋势候选：指数平滑',
    'arima':'走势延续候选', 'kalman':'水平与趋势降噪',
    'garch':'波动风险参照', 'mean_reversion':'反转候选',
    'direct_ridge':'多周期收益候选：C 版回放', 'wyckoff_panel':'量价承接与板块联动收益信号',
    'hgb_sklearn':'非线性收益回归', 'knn':'历史近邻参照',
    'svr':'相似状态：RBF 核平滑，非标准 SVR', 'random_forest':'回归树集成对照', 'extra_trees':'随机化树回归对照',
    'xgboost':'轻量提升树桩，非原生 XGBoost', 'lightgbm':'轻量树桩，非面板 LightGBM',
    'lstm':'门控指数记忆，非神经网络 LSTM', 'ensemble':'价格预测融合，非托管 blend',
}

PACKAGE_IMPORTS = {
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "tensorflow": "tensorflow",
    "arch": "arch",
    "pykalman": "pykalman",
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
