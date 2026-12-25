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
    ReturnStackingForecaster,
    RidgeRegressionForecaster,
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
    MovingAverageForecaster,
    NaiveForecaster,
    ProphetStyleForecaster,
    ThetaForecaster,
)


@dataclass(frozen=True)
class ModelSpec:
    factory: Callable[[], ForecastModel]
    production_package: str | None = None


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "naive": ModelSpec(NaiveForecaster),
    "ma": ModelSpec(MovingAverageForecaster),
    "ets": ModelSpec(ETSForecaster, "statsmodels"),
    "arima": ModelSpec(ARIMAForecaster, "statsmodels"),
    "prophet": ModelSpec(ProphetStyleForecaster, "prophet"),
    "kalman": ModelSpec(KalmanTrendForecaster, "pykalman"),
    "garch": ModelSpec(GARCHRiskForecaster, "arch"),
    "theta": ModelSpec(ThetaForecaster, "statsmodels"),
    "mean_reversion": ModelSpec(MeanReversionForecaster, "statsmodels"),
    "ridge": ModelSpec(RidgeRegressionForecaster, "scikit-learn"),
    "direct_ridge": ModelSpec(DirectVolScaledRidgeForecaster),
    "wyckoff_panel": ModelSpec(WyckoffPanelForecaster),
    "hgb_sklearn": ModelSpec(SklearnHGBForecaster, "scikit-learn"),
    "return_stack": ModelSpec(ReturnStackingForecaster, "scikit-learn"),
    "knn": ModelSpec(KNNPatternForecaster, "scikit-learn"),
    "svr": ModelSpec(KernelSVRForecaster, "scikit-learn"),
    "random_forest": ModelSpec(RandomForestForecaster, "scikit-learn"),
    "extra_trees": ModelSpec(ExtraTreesForecaster, "scikit-learn"),
    "xgboost": ModelSpec(GradientBoostingStumpForecaster, "xgboost"),
    "lightgbm": ModelSpec(LightGBMStyleForecaster, "lightgbm"),
    "lstm": ModelSpec(SequenceMomentumForecaster, "tensorflow"),
    "ensemble": ModelSpec(EnsembleForecaster),
}


PACKAGE_IMPORTS = {
    "scikit-learn": "sklearn",
    "statsmodels": "statsmodels",
    "prophet": "prophet",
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
        row["production_package"] = spec.production_package
        package_name = PACKAGE_IMPORTS.get(spec.production_package or "")
        row["production_package_installed"] = (
            importlib.util.find_spec(package_name) is not None if package_name else True
        )
        row["runtime"] = "native" if info.is_native else "external"
        models.append(row)
    return models
