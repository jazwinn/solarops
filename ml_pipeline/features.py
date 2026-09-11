"""Domain feature engineering for PV string fault classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

EPS: float = 1e-5

RAW_NUMERIC_FEATURES: list[str] = [
    "irradiance_wm2",
    "ambient_temp_c",
    "module_temp_c",
    "v_mp_v",
    "i_mp_a",
    "v_oc_v",
    "i_sc_a",
    "panel_age_years",
]
CATEGORICAL_FEATURE: str = "inverter_model"
ENGINEERED_FEATURES: list[str] = [
    "power_actual_w",
    "irradiance_normalized_power",
    "voltage_ratio",
    "current_ratio",
    "thermal_delta_c",
    "thermal_per_irradiance",
]
TARGET: str = "fault_label"
ID_COLUMNS: list[str] = ["string_id"]


def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the physics-derived features (pure function, no fitting)."""
    out = pd.DataFrame(index=df.index)
    out["power_actual_w"] = df["v_mp_v"] * df["i_mp_a"]
    out["irradiance_normalized_power"] = out["power_actual_w"] / (df["irradiance_wm2"] + EPS)
    out["voltage_ratio"] = df["v_mp_v"] / (df["v_oc_v"] + EPS)
    out["current_ratio"] = df["i_mp_a"] / (df["i_sc_a"] + EPS)
    out["thermal_delta_c"] = df["module_temp_c"] - df["ambient_temp_c"]
    out["thermal_per_irradiance"] = out["thermal_delta_c"] / (df["irradiance_wm2"] + EPS)
    return out


class PVFeatureEngineer(BaseEstimator, TransformerMixin):
    """Turn raw string telemetry into model-ready features.

    Output columns = raw numeric telemetry + engineered physics features +
    one-hot inverter model. The inverter model matters because it fixes the
    number of modules per string, without which absolute string voltage (and
    hence a line-to-line fault) is ambiguous.

    Unknown inverter models at inference time encode as all-zeros.
    """

    def __init__(self, include_raw: bool = True, encode_inverter: bool = True) -> None:
        self.include_raw = include_raw
        self.encode_inverter = encode_inverter

    def fit(self, X: pd.DataFrame, y: Any = None) -> "PVFeatureEngineer":
        X = self._validate(X)
        self.inverter_categories_: list[str] = (
            sorted(X[CATEGORICAL_FEATURE].astype(str).unique().tolist())
            if self.encode_inverter and CATEGORICAL_FEATURE in X
            else []
        )
        self.feature_names_out_: list[str] = self._build_feature_names()
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_out_")
        X = self._validate(X)
        parts: list[pd.DataFrame] = []
        if self.include_raw:
            parts.append(X[RAW_NUMERIC_FEATURES].astype(float))
        parts.append(compute_engineered_features(X))
        if self.inverter_categories_:
            inv = X[CATEGORICAL_FEATURE].astype(str) if CATEGORICAL_FEATURE in X else pd.Series("", index=X.index)
            onehot = pd.DataFrame(
                {f"inv__{cat}": (inv == cat).astype(float) for cat in self.inverter_categories_},
                index=X.index,
            )
            parts.append(onehot)
        out = pd.concat(parts, axis=1)
        out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return out[self.feature_names_out_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)

    # ------------------------------------------------------------------
    def _build_feature_names(self) -> list[str]:
        names = list(RAW_NUMERIC_FEATURES) if self.include_raw else []
        names += ENGINEERED_FEATURES
        names += [f"inv__{cat}" for cat in self.inverter_categories_]
        return names

    @staticmethod
    def _validate(X: Any) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PVFeatureEngineer expects a pandas DataFrame with named telemetry columns.")
        missing = [c for c in RAW_NUMERIC_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Telemetry is missing required columns: {missing}")
        return X
