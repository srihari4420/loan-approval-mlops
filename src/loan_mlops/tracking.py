"""MLflow integration.

Wraps the existing model.py with run logging, parameter capture, and registry pushes.
The training entrypoint becomes:  load -> split -> train -> evaluate -> log -> register.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def configure(tracking_uri: str, experiment_name: str = "loan_default") -> None:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_run(
    pipeline: Pipeline,
    params: dict[str, Any],
    cv_results: dict[str, Any],
    test_metrics: dict[str, float],
    model_type: str,
    register_as: str | None = None,
    artifacts: dict[str, Path] | None = None,
) -> str:
    """Log one training run. Returns the MLflow run_id."""
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_type)
        mlflow.log_metrics(
            {
                "cv_auc_mean": cv_results["cv_score_mean"],
                "cv_auc_std": cv_results["cv_score_std"],
                "test_auc": test_metrics["test_auc"],
                "test_avg_precision": test_metrics["test_avg_precision"],
            }
        )
        for i, score in enumerate(cv_results["cv_score_folds"]):
            mlflow.log_metric("cv_auc_fold", score, step=i)

        # Log artifacts (SHAP plot, classification report, etc.)
        if artifacts:
            for name, path in artifacts.items():
                if path.exists():
                    mlflow.log_artifact(str(path), artifact_path=name)

        # Log the model itself. Different MLflow flavours per algorithm.
        if model_type == "xgboost":
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                registered_model_name=register_as,
            )
        else:
            mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                registered_model_name=register_as,
            )

        logger.info(
            "Logged MLflow run",
            extra={"run_id": run.info.run_id, "registered_as": register_as},
        )
        return run.info.run_id  # type: ignore[no-any-return]


def load_from_registry(model_name: str, stage: str = "Production") -> Pipeline:
    """Load the current production model from the registry."""
    uri = f"models:/{model_name}/{stage}"
    logger.info("Loading model from registry", extra={"uri": uri})
    return mlflow.sklearn.load_model(uri)


def promote_to_production(model_name: str, version: int) -> None:
    """Move a registered model version to Production stage."""
    client = mlflow.MlflowClient()
    # Archive whatever's currently Production
    for mv in client.search_model_versions(f"name='{model_name}'"):
        if mv.current_stage == "Production":
            client.transition_model_version_stage(
                name=model_name, version=mv.version, stage="Archived"
            )
            logger.info(
                "Archived previous production",
                extra={"version": mv.version, "name": model_name},
            )

    client.transition_model_version_stage(name=model_name, version=version, stage="Production")
    logger.info(
        "Promoted to production",
        extra={"version": version, "name": model_name},
    )
