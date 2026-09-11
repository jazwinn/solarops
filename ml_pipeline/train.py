"""Train, tune and register the PV fault classifier.

Pipeline: PVFeatureEngineer -> StandardScaler -> {HistGradientBoosting | RandomForest}
Tuning:   GridSearchCV over both model families with StratifiedKFold, macro-F1.
Tracking: params, CV + holdout metrics, per-class precision/recall and the model
          are logged to MLflow; a joblib copy is written to artifacts/ for fast
          container start-up.

Usage:
    python -m ml_pipeline.train [--cv-folds 5] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.logging_utils import get_logger  # noqa: E402
from core.settings import Settings, get_settings  # noqa: E402
from ml_pipeline.features import TARGET, PVFeatureEngineer  # noqa: E402

logger = get_logger(__name__)

# Types MLflow's skops serializer must be told to trust. Both are produced by
# this training job (our transformer + sklearn's HGB tree predictor).
SKOPS_TRUSTED_TYPES: list[str] = [
    "ml_pipeline.features.PVFeatureEngineer",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def build_pipeline(seed: int) -> Pipeline:
    """Base pipeline; the `clf` step is swapped by the grid search."""
    pipe = Pipeline(
        steps=[
            ("features", PVFeatureEngineer()),
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(random_state=seed)),
        ]
    )
    pipe.set_output(transform="pandas")
    return pipe


def build_param_grid(seed: int, quick: bool = False) -> list[dict[str, list[Any]]]:
    """Search space spanning both model families."""
    if quick:
        return [
            {"clf": [HistGradientBoostingClassifier(random_state=seed)], "clf__max_iter": [100]},
            {"clf": [RandomForestClassifier(random_state=seed, n_jobs=-1)], "clf__n_estimators": [100]},
        ]
    return [
        {
            "clf": [HistGradientBoostingClassifier(random_state=seed, early_stopping=False)],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [None, 6],
            "clf__max_iter": [250],
            "clf__l2_regularization": [0.0, 1.0],
            "clf__class_weight": [None, "balanced"],
        },
        {
            "clf": [RandomForestClassifier(random_state=seed, n_jobs=-1)],
            "clf__n_estimators": [300],
            "clf__max_depth": [None, 16],
            "clf__min_samples_leaf": [1, 3],
            "clf__class_weight": [None, "balanced"],
        },
    ]


def load_dataset(settings: Settings) -> tuple[pd.DataFrame, pd.Series]:
    if not settings.telemetry_csv.exists():
        raise FileNotFoundError(
            f"{settings.telemetry_csv} not found. Run `python -m scripts.seed_data` first."
        )
    df = pd.read_csv(settings.telemetry_csv)
    return df.drop(columns=[TARGET]), df[TARGET]


def _per_class_metrics(report: dict[str, Any], classes: list[str]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for cls in classes:
        metrics[f"test_precision__{cls}"] = float(report[cls]["precision"])
        metrics[f"test_recall__{cls}"] = float(report[cls]["recall"])
        metrics[f"test_f1__{cls}"] = float(report[cls]["f1-score"])
    return metrics


def _configure_mlflow(settings: Settings) -> None:
    """Point MLflow at the tracking server/DB and ensure the experiment exists.

    Local (non-HTTP) backends get an explicit artifact location so artifacts land
    in ./mlruns regardless of the current working directory; a remote tracking
    server manages its own artifact store.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    name = settings.mlflow_experiment_name
    if mlflow.get_experiment_by_name(name) is None:
        is_remote = settings.mlflow_tracking_uri.startswith(("http://", "https://"))
        mlflow.create_experiment(name, artifact_location=None if is_remote else settings.mlflow_artifact_location)
    mlflow.set_experiment(name)


def _describe_estimator(est: Any) -> str:
    return type(est).__name__


def train(cv_folds: int = 5, test_size: float = 0.2, quick: bool = False, settings: Settings | None = None) -> dict[str, Any]:
    """Run the full training job and return a summary dict."""
    settings = settings or get_settings()
    seed = settings.random_seed
    X, y = load_dataset(settings)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    classes = sorted(y.unique().tolist())

    _configure_mlflow(settings)

    search = GridSearchCV(
        estimator=build_pipeline(seed),
        param_grid=build_param_grid(seed, quick),
        scoring={"f1_macro": "f1_macro", "f1_weighted": "f1_weighted"},
        refit="f1_macro",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
        n_jobs=-1,
        return_train_score=False,
    )

    with mlflow.start_run(run_name=f"gridsearch-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}") as run:
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0

        best: Pipeline = search.best_estimator_
        best_idx = int(search.best_index_)
        cv_macro = float(search.cv_results_["mean_test_f1_macro"][best_idx])
        cv_weighted = float(search.cv_results_["mean_test_f1_weighted"][best_idx])

        y_pred = best.predict(X_test)
        test_macro = float(f1_score(y_test, y_pred, average="macro"))
        test_weighted = float(f1_score(y_test, y_pred, average="weighted"))
        report = classification_report(y_test, y_pred, labels=classes, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=classes)

        best_params = {
            k: (_describe_estimator(v) if k == "clf" else v) for k, v in search.best_params_.items()
        }
        mlflow.log_params(
            {
                "model_family": best_params["clf"],
                **{k: str(v) for k, v in best_params.items() if k != "clf"},
                "cv_folds": cv_folds,
                "test_size": test_size,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "n_candidates": len(search.cv_results_["params"]),
                "random_seed": seed,
            }
        )
        metrics = {
            "cv_macro_f1": cv_macro,
            "cv_weighted_f1": cv_weighted,
            "test_macro_f1": test_macro,
            "test_weighted_f1": test_weighted,
            "fit_seconds": fit_seconds,
            **_per_class_metrics(report, classes),
        }
        mlflow.log_metrics(metrics)

        # Leaderboard of every candidate, per model family.
        leaderboard = pd.DataFrame(
            {
                "model_family": [_describe_estimator(p["clf"]) for p in search.cv_results_["params"]],
                "params": [
                    json.dumps({k: str(v) for k, v in p.items() if k != "clf"}) for p in search.cv_results_["params"]
                ],
                "cv_macro_f1": search.cv_results_["mean_test_f1_macro"],
                "cv_macro_f1_std": search.cv_results_["std_test_f1_macro"],
                "cv_weighted_f1": search.cv_results_["mean_test_f1_weighted"],
            }
        ).sort_values("cv_macro_f1", ascending=False)
        for family, grp in leaderboard.groupby("model_family"):
            mlflow.log_metric(f"cv_macro_f1_best__{family}", float(grp["cv_macro_f1"].max()))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "classification_report.json").write_text(json.dumps(report, indent=2))
            pd.DataFrame(cm, index=classes, columns=classes).to_csv(tmp_path / "confusion_matrix.csv")
            leaderboard.to_csv(tmp_path / "cv_leaderboard.csv", index=False)
            mlflow.log_artifacts(str(tmp_path), artifact_path="evaluation")

        signature = mlflow.models.infer_signature(X_test.head(50), best.predict_proba(X_test.head(50)))
        mlflow.sklearn.log_model(
            best,
            name="model",
            signature=signature,
            input_example=X_test.head(3),
            code_paths=[str(Path(__file__).resolve().parent)],
            # Only types this repo itself produces; reviewed and trusted.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        # Fast-start fallback for the API container.
        settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best, settings.model_path)
        metadata = {
            "mlflow_run_id": run.info.run_id,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_family": best_params["clf"],
            "best_params": {k: str(v) for k, v in best_params.items()},
            "classes": [str(c) for c in best.classes_],
            "feature_names": list(best.named_steps["features"].get_feature_names_out()),
            "metrics": {k: round(v, 4) for k, v in metrics.items()},
        }
        settings.model_metadata_path.write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(settings.model_metadata_path))

    logger.info(
        "training_complete",
        extra={
            "run_id": run.info.run_id,
            "model_family": best_params["clf"],
            "best_params": metadata["best_params"],
            "cv_macro_f1": round(cv_macro, 4),
            "test_macro_f1": round(test_macro, 4),
            "test_weighted_f1": round(test_weighted, 4),
            "fit_seconds": round(fit_seconds, 1),
            "model_path": str(settings.model_path),
        },
    )
    print("\n" + classification_report(y_test, y_pred, labels=classes, digits=4, zero_division=0))
    print(pd.DataFrame(cm, index=classes, columns=classes).to_string())
    print("\nTop candidates (CV macro-F1):")
    print(leaderboard.head(6).to_string(index=False))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--quick", action="store_true", help="Tiny grid for smoke tests / CI.")
    args = parser.parse_args()
    train(cv_folds=args.cv_folds, test_size=args.test_size, quick=args.quick)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
