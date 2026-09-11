"""Model loading + per-prediction SHAP explanations."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Literal, Mapping

import joblib
import numpy as np
import pandas as pd
import shap
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

from core.logging_utils import get_logger
from core.settings import get_settings

logger = get_logger(__name__)

TOP_K_DRIVERS: int = 3


class FaultDriver(BaseModel):
    """One SHAP feature attribution for the predicted class."""

    feature: str
    value: float = Field(description="Feature value before scaling (physical units).")
    shap_value: float = Field(description="Signed SHAP contribution toward the predicted class.")
    direction: Literal["increases", "decreases"] = Field(
        description="Whether this feature pushes the model toward or away from the predicted fault."
    )
    magnitude: float = Field(ge=0.0)


class FaultPrediction(BaseModel):
    predicted_fault: str
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: dict[str, float]
    top_drivers: list[FaultDriver]
    explanation_units: str = Field(
        description="Space SHAP values are expressed in (log-odds for boosting, probability for forests)."
    )
    latency_ms: float | None = None


def _normalise_shap(raw: Any, n_samples: int, n_features: int, n_classes: int) -> np.ndarray:
    """Coerce any SHAP output layout into shape (n_samples, n_features, n_classes)."""
    if isinstance(raw, shap.Explanation):
        raw = raw.values
    if isinstance(raw, list):  # legacy: one (n, f) array per class
        arr = np.stack([np.asarray(a) for a in raw], axis=-1)
    else:
        arr = np.asarray(raw)
    if arr.ndim == 2:  # binary / single-output: (n, f) -> treat as positive class
        arr = np.stack([-arr, arr], axis=-1) if n_classes == 2 else arr[..., None]
    if arr.shape == (n_samples, n_classes, n_features):
        arr = np.transpose(arr, (0, 2, 1))
    if arr.shape != (n_samples, n_features, n_classes):
        raise ValueError(f"Unexpected SHAP output shape {arr.shape}; expected {(n_samples, n_features, n_classes)}")
    return arr


class FaultPredictor:
    """Wraps a fitted sklearn Pipeline and a SHAP TreeExplainer on its final estimator."""

    def __init__(self, pipeline: Pipeline) -> None:
        if not isinstance(pipeline, Pipeline) or len(pipeline.steps) < 2:
            raise TypeError("Expected a fitted sklearn Pipeline ending in a tree-based classifier.")
        self.pipeline = pipeline
        self.preprocessor: Pipeline = pipeline[:-1]
        self.classifier = pipeline[-1]
        self.classes: list[str] = [str(c) for c in self.classifier.classes_]
        self.feature_engineer = pipeline.named_steps.get("features", pipeline[0])
        self.feature_names: list[str] = list(self.feature_engineer.get_feature_names_out())
        self.explainer = shap.TreeExplainer(self.classifier)
        self.explanation_units = (
            "probability" if type(self.classifier).__name__.startswith("RandomForest") else "log_odds"
        )

    # ------------------------------------------------------------------
    @classmethod
    def from_path(cls, path: Path | str | None = None) -> "FaultPredictor":
        path = Path(path) if path else get_settings().model_path
        if not path.exists():
            raise FileNotFoundError(f"No model at {path}. Run `python -m ml_pipeline.train` first.")
        pipeline = joblib.load(path)
        logger.info("model_loaded", extra={"path": str(path), "estimator": type(pipeline[-1]).__name__})
        return cls(pipeline)

    # ------------------------------------------------------------------
    @staticmethod
    def _to_frame(telemetry: Mapping[str, Any] | list[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(telemetry, pd.DataFrame):
            return telemetry.reset_index(drop=True)
        if isinstance(telemetry, Mapping):
            return pd.DataFrame([dict(telemetry)])
        return pd.DataFrame([dict(t) for t in telemetry])

    def predict(
        self, telemetry: Mapping[str, Any] | list[Mapping[str, Any]] | pd.DataFrame, top_k: int = TOP_K_DRIVERS
    ) -> list[FaultPrediction]:
        """Predict faults and SHAP drivers for one or many telemetry records."""
        t0 = time.perf_counter()
        X = self._to_frame(telemetry)
        engineered = self.feature_engineer.transform(X)  # physical units, for reporting
        model_input = self.preprocessor.transform(X)  # scaled, what the trees see
        proba = self.classifier.predict_proba(model_input)

        raw_shap = self.explainer.shap_values(model_input)
        shap_arr = _normalise_shap(raw_shap, len(X), len(self.feature_names), len(self.classes))

        per_row_ms = (time.perf_counter() - t0) * 1000.0 / max(len(X), 1)
        results: list[FaultPrediction] = []
        for i in range(len(X)):
            cls_idx = int(np.argmax(proba[i]))
            contrib = shap_arr[i, :, cls_idx]
            order = np.argsort(-np.abs(contrib))[:top_k]
            drivers = [
                FaultDriver(
                    feature=self.feature_names[j],
                    value=round(float(engineered.iloc[i, j]), 4),
                    shap_value=round(float(contrib[j]), 4),
                    direction="increases" if contrib[j] >= 0 else "decreases",
                    magnitude=round(float(abs(contrib[j])), 4),
                )
                for j in order
            ]
            results.append(
                FaultPrediction(
                    predicted_fault=self.classes[cls_idx],
                    confidence=round(float(proba[i, cls_idx]), 4),
                    class_probabilities={c: round(float(p), 4) for c, p in zip(self.classes, proba[i])},
                    top_drivers=drivers,
                    explanation_units=self.explanation_units,
                    latency_ms=round(per_row_ms, 2),
                )
            )
        return results


# ----------------------------------------------------------------------
# Process-wide singleton used by the agent tool and the API.
_predictor: FaultPredictor | None = None
_lock = threading.Lock()


def get_predictor(path: Path | str | None = None, reload: bool = False) -> FaultPredictor:
    global _predictor
    with _lock:
        if _predictor is None or reload:
            _predictor = FaultPredictor.from_path(path)
        return _predictor


def predict_fault(telemetry: Mapping[str, Any], top_k: int = TOP_K_DRIVERS) -> FaultPrediction:
    """Predict the fault class + top SHAP drivers for a single telemetry record."""
    return get_predictor().predict(telemetry, top_k=top_k)[0]
