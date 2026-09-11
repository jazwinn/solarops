"""Unit + integration tests.

Coverage: seed data physics, reference docs, feature engineering,
training/MLflow logging and SHAP explanation shapes. Every test runs
offline against temp directories.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.settings import Settings
from ml_pipeline.features import (
    ENGINEERED_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET,
    PVFeatureEngineer,
    compute_engineered_features,
)
from ml_pipeline.inference import FaultPrediction, FaultPredictor, _normalise_shap
from ml_pipeline.train import train
from scripts.seed_data import FAULT_CLASSES, INVERTER_MODELS, generate_telemetry, write_reference_docs

# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def telemetry() -> pd.DataFrame:
    return generate_telemetry(n_rows=1500, seed=7)


@pytest.fixture(scope="module")
def tmp_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    root = tmp_path_factory.mktemp("solarops")
    return Settings(
        data_dir=root / "data",
        artifacts_dir=root / "artifacts",
        mlflow_tracking_uri=f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        mlflow_artifact_location=(root / "mlruns").as_uri(),
        mlflow_experiment_name="test-experiment",
        _env_file=None,  # type: ignore[call-arg]
    )


@pytest.fixture(scope="module")
def trained(tmp_settings: Settings, telemetry: pd.DataFrame) -> dict:
    tmp_settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    telemetry.to_csv(tmp_settings.telemetry_csv, index=False)
    return train(cv_folds=3, quick=True, settings=tmp_settings)


@pytest.fixture(scope="module")
def predictor(trained: dict, tmp_settings: Settings) -> FaultPredictor:
    return FaultPredictor.from_path(tmp_settings.model_path)


# ----------------------------------------------------------------------------
# Phase 1: seed data
# ----------------------------------------------------------------------------


class TestSeedData:
    EXPECTED_COLUMNS = [
        "string_id", "inverter_model", "irradiance_wm2", "ambient_temp_c", "module_temp_c",
        "v_mp_v", "i_mp_a", "v_oc_v", "i_sc_a", "panel_age_years", "fault_label",
    ]

    def test_schema_and_classes(self, telemetry: pd.DataFrame) -> None:
        assert list(telemetry.columns) == self.EXPECTED_COLUMNS
        assert len(telemetry) == 1500
        assert set(telemetry[TARGET]) == set(FAULT_CLASSES)
        assert not telemetry.isna().any().any()
        assert set(telemetry["inverter_model"]) <= set(INVERTER_MODELS)

    def test_reproducible(self) -> None:
        pd.testing.assert_frame_equal(generate_telemetry(200, seed=1), generate_telemetry(200, seed=1))

    def test_physical_bounds(self, telemetry: pd.DataFrame) -> None:
        assert (telemetry["i_mp_a"] >= 0).all() and (telemetry["i_sc_a"] >= 0).all()
        assert telemetry["irradiance_wm2"].between(100, 1250).all()
        assert telemetry["panel_age_years"].between(0, 15).all()
        # Vmp can never meaningfully exceed Voc (allow instrument noise).
        assert (telemetry["v_mp_v"] <= telemetry["v_oc_v"] * 1.03).all()
        # Strings stay within the 1500 V max DC input rating.
        assert telemetry["v_oc_v"].max() < 1500

    def test_fault_signatures(self, telemetry: pd.DataFrame) -> None:
        feats = pd.concat([telemetry, compute_engineered_features(telemetry)], axis=1)
        by = feats.groupby(TARGET)
        normal = by.get_group("Normal")
        # Open circuit: essentially no current.
        assert by.get_group("Open_Circuit")["i_mp_a"].max() < 0.6
        # Shading: bypass diodes drop Vmp/Voc well below healthy.
        assert by.get_group("Partial_Shading")["voltage_ratio"].median() < normal["voltage_ratio"].median() - 0.03
        # Hotspot: hotter per unit irradiance than healthy strings.
        assert (
            by.get_group("Hotspot_Degradation")["thermal_per_irradiance"].median()
            > normal["thermal_per_irradiance"].median()
        )
        # Line-to-line: lower Voc than a healthy string on the same inverter model.
        for model in INVERTER_MODELS:
            ll = feats[(feats[TARGET] == "Line_to_Line_Fault") & (feats["inverter_model"] == model)]
            ok = feats[(feats[TARGET] == "Normal") & (feats["inverter_model"] == model)]
            if len(ll) and len(ok):
                assert ll["v_oc_v"].median() < ok["v_oc_v"].median() * 0.93

    def test_reference_docs(self, tmp_path: Path) -> None:
        paths = write_reference_docs(tmp_path)
        assert {p.name for p in paths} == {
            "iec_62446_safety_and_testing.md",
            "inverter_fault_manual_sun2000.md",
            "pv_module_warranty_terms.md",
        }
        for path in paths:
            text = path.read_text(encoding="utf-8")
            assert text.startswith("---\n")
            for key in ("doc_id:", "doc_type:", "citation_prefix:"):
                assert key in text.split("---")[1]
            assert re.search(r"^### \d+\.\d+ ", text, flags=re.M), "numbered subsections required for citations"
            assert re.search(r"^\|---", text, flags=re.M), "markdown tables required"
        iec = (tmp_path / "iec_62446_safety_and_testing.md").read_text(encoding="utf-8")
        assert "Greater than 15 C" in iec and "Greater than 25 C" in iec
        assert "0.55 percent" in (tmp_path / "pv_module_warranty_terms.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------
# Phase 2: feature engineering
# ----------------------------------------------------------------------------


def _row(**overrides: float | str) -> dict:
    base = {
        "string_id": "INV01-S01", "inverter_model": "SUN2000-215KTL-H3",
        "irradiance_wm2": 800.0, "ambient_temp_c": 25.0, "module_temp_c": 45.0,
        "v_mp_v": 1100.0, "i_mp_a": 10.0, "v_oc_v": 1350.0, "i_sc_a": 11.0, "panel_age_years": 5.0,
    }
    base.update(overrides)
    return base


class TestFeatures:
    def test_engineered_values(self) -> None:
        out = compute_engineered_features(pd.DataFrame([_row()])).iloc[0]
        assert out["power_actual_w"] == pytest.approx(11_000.0)
        assert out["irradiance_normalized_power"] == pytest.approx(11_000.0 / 800.0, rel=1e-6)
        assert out["voltage_ratio"] == pytest.approx(1100.0 / 1350.0, rel=1e-6)
        assert out["current_ratio"] == pytest.approx(10.0 / 11.0, rel=1e-6)
        assert out["thermal_delta_c"] == pytest.approx(20.0)
        assert out["thermal_per_irradiance"] == pytest.approx(20.0 / 800.0, rel=1e-6)

    def test_transformer_output_and_names(self, telemetry: pd.DataFrame) -> None:
        fe = PVFeatureEngineer().fit(telemetry)
        out = fe.transform(telemetry)
        expected = RAW_NUMERIC_FEATURES + ENGINEERED_FEATURES + [f"inv__{m}" for m in sorted(INVERTER_MODELS)]
        assert list(out.columns) == expected == list(fe.get_feature_names_out())
        assert np.isfinite(out.to_numpy()).all()
        assert (out.filter(like="inv__").sum(axis=1) == 1).all()

    def test_zero_denominators_are_finite(self) -> None:
        df = pd.DataFrame([_row(irradiance_wm2=0.0, v_oc_v=0.0, i_sc_a=0.0, i_mp_a=0.0)])
        out = PVFeatureEngineer().fit(df).transform(df)
        assert np.isfinite(out.to_numpy()).all()

    def test_unknown_inverter_encodes_zero(self, telemetry: pd.DataFrame) -> None:
        fe = PVFeatureEngineer().fit(telemetry)
        out = fe.transform(pd.DataFrame([_row(inverter_model="UNKNOWN-9000")]))
        assert out.filter(like="inv__").to_numpy().sum() == 0

    def test_missing_column_raises(self) -> None:
        df = pd.DataFrame([_row()]).drop(columns=["v_oc_v"])
        with pytest.raises(ValueError, match="v_oc_v"):
            PVFeatureEngineer().fit(df)

    def test_rejects_non_dataframe(self) -> None:
        with pytest.raises(TypeError):
            PVFeatureEngineer().fit(np.zeros((2, 8)))


# ----------------------------------------------------------------------------
# Phase 2: training + MLflow
# ----------------------------------------------------------------------------


class TestTraining:
    def test_artifacts_written(self, trained: dict, tmp_settings: Settings) -> None:
        assert tmp_settings.model_path.exists()
        meta = json.loads(tmp_settings.model_metadata_path.read_text())
        assert set(meta["classes"]) == set(FAULT_CLASSES)
        assert meta["model_family"] in {"HistGradientBoostingClassifier", "RandomForestClassifier"}
        assert meta["metrics"]["cv_macro_f1"] > 0.80
        assert meta["metrics"]["test_macro_f1"] > 0.80

    def test_mlflow_run_logged(self, trained: dict, tmp_settings: Settings) -> None:
        client = mlflow.MlflowClient(tracking_uri=tmp_settings.mlflow_tracking_uri)
        run = client.get_run(trained["mlflow_run_id"])
        for key in ("cv_macro_f1", "cv_weighted_f1", "test_macro_f1", "test_weighted_f1"):
            assert key in run.data.metrics
        for cls in FAULT_CLASSES:
            assert f"test_precision__{cls}" in run.data.metrics
            assert f"test_recall__{cls}" in run.data.metrics
        assert "model_family" in run.data.params
        artifacts = {a.path for a in client.list_artifacts(run.info.run_id, "evaluation")}
        assert "evaluation/confusion_matrix.csv" in artifacts
        logged_models = mlflow.search_logged_models(experiment_ids=[run.info.experiment_id], output_format="list")
        assert any(m.source_run_id == run.info.run_id for m in logged_models)


# ----------------------------------------------------------------------------
# Phase 2: inference + SHAP
# ----------------------------------------------------------------------------


class TestInference:
    def test_single_prediction_contract(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        row = telemetry.drop(columns=[TARGET]).iloc[0].to_dict()
        pred = predictor.predict(row)[0]
        assert isinstance(pred, FaultPrediction)
        assert pred.predicted_fault in FAULT_CLASSES
        assert set(pred.class_probabilities) == set(FAULT_CLASSES)
        assert sum(pred.class_probabilities.values()) == pytest.approx(1.0, abs=1e-3)
        assert pred.confidence == pytest.approx(max(pred.class_probabilities.values()))
        assert pred.latency_ms is not None and pred.latency_ms > 0

    def test_top_drivers_shape_and_order(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        preds = predictor.predict(telemetry.drop(columns=[TARGET]).head(10))
        assert len(preds) == 10
        for p in preds:
            assert len(p.top_drivers) == 3
            mags = [d.magnitude for d in p.top_drivers]
            assert mags == sorted(mags, reverse=True)
            for d in p.top_drivers:
                assert d.feature in predictor.feature_names
                assert d.direction == ("increases" if d.shap_value >= 0 else "decreases")
                assert d.magnitude == pytest.approx(abs(d.shap_value))

    def test_shap_additivity(self, predictor: FaultPredictor, telemetry: pd.DataFrame) -> None:
        """SHAP values + base value must reconstruct the model's raw output."""
        X = predictor.preprocessor.transform(telemetry.drop(columns=[TARGET]).head(20))
        shap_arr = _normalise_shap(
            predictor.explainer.shap_values(X), len(X), len(predictor.feature_names), len(predictor.classes)
        )
        base = np.asarray(predictor.explainer.expected_value).reshape(-1)
        reconstructed = shap_arr.sum(axis=1) + base
        clf = predictor.classifier
        raw = clf.decision_function(X) if hasattr(clf, "decision_function") else clf.predict_proba(X)
        np.testing.assert_allclose(reconstructed, raw, atol=1e-3)

    def test_predicts_clear_open_circuit(self, predictor: FaultPredictor) -> None:
        pred = predictor.predict(_row(i_mp_a=0.02, i_sc_a=0.05, v_mp_v=1340.0))[0]
        assert pred.predicted_fault == "Open_Circuit"

    def test_random_forest_explainer(self, telemetry: pd.DataFrame) -> None:
        pipe = Pipeline(
            [("features", PVFeatureEngineer()), ("scaler", StandardScaler()),
             ("clf", RandomForestClassifier(n_estimators=20, max_depth=6, random_state=0))]
        ).set_output(transform="pandas")
        pipe.fit(telemetry.drop(columns=[TARGET]), telemetry[TARGET])
        preds = FaultPredictor(pipe).predict(telemetry.drop(columns=[TARGET]).head(4))
        assert len(preds) == 4 and all(len(p.top_drivers) == 3 for p in preds)
        assert preds[0].explanation_units == "probability"


@pytest.mark.parametrize(
    "layout", ["list", "n_f_k", "n_k_f"],
)
def test_normalise_shap_layouts(layout: str) -> None:
    n, f, k = 4, 6, 5
    ref = np.random.default_rng(0).normal(size=(n, f, k))
    raw = {
        "list": [ref[..., c] for c in range(k)],
        "n_f_k": ref,
        "n_k_f": np.transpose(ref, (0, 2, 1)),
    }[layout]
    np.testing.assert_allclose(_normalise_shap(raw, n, f, k), ref)
