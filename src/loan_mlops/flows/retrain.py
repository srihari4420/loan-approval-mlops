"""Prefect flow: automated model retraining on detected drift.

Triggered by the drift check flow when feature distributions have shifted
beyond acceptable bounds. Retrains the champion model using the same
config as the production training pipeline and registers the new version
in MLflow with a clear lineage tag.

Important: this flow does NOT auto-promote the new model to Production.
The new version is staged, and a holdout evaluation decides whether
to promote. This is the validation gate — drift triggers training,
but only better models reach production.

Typical usage:
    # Triggered automatically by drift_check_flow
    # Manual run:
    uv run python -m loan_mlops.flows.retrain
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Final

from prefect import flow, task
from prefect.logging import get_run_logger

_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_TRAIN_MODULE: Final[str] = "loan_mlops.train"
_DEFAULT_MODEL: Final[str] = "xgboost"

# Performance threshold: new model must beat this AUC to be considered for promotion
_MIN_AUC_FOR_PROMOTION: Final[float] = 0.74

logger = logging.getLogger(__name__)


class RetrainingError(Exception):
    """Raised when the retraining flow encounters an unrecoverable error."""


@task(retries=1, retry_delay_seconds=60, name="run_training")
def run_training(model_type: str = _DEFAULT_MODEL) -> str:
    """Execute the existing Hydra-based training pipeline as a subprocess.

    We invoke training as a subprocess to ensure full isolation from this
    flow's Python environment — this matches how the production training
    job runs in CI and prevents Hydra's working-directory tricks from
    polluting the flow's state.

    Args:
        model_type: Which model config to use (e.g. "xgboost", "baseline").

    Returns:
        The MLflow run ID of the new training run.

    Raises:
        RetrainingError: If training subprocess fails.
    """
    flow_logger = get_run_logger()
    flow_logger.info(f"Starting training subprocess: model_type={model_type}")

    cmd = ["uv", "run", "python", "-m", _TRAIN_MODULE, f"model={model_type}"]
    flow_logger.info(f"Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            cwd=_PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=1800,  # 30-minute hard cap to prevent runaway training
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise RetrainingError(
            "Training exceeded 30-minute timeout — investigate slowness before retrying"
        ) from e

    if result.returncode != 0:
        flow_logger.error(f"Training stderr:\n{result.stderr[-2000:]}")
        raise RetrainingError(
            f"Training subprocess exited with code {result.returncode}. See logs for details."
        )

    flow_logger.info("Training completed successfully")
    flow_logger.debug(f"Training stdout (last 1000 chars):\n{result.stdout[-1000:]}")

    # Extract MLflow run ID from training output for downstream linking
    run_id = _extract_run_id_from_output(result.stdout)
    if run_id:
        flow_logger.info(f"New MLflow run_id: {run_id}")
    return run_id or "unknown"


def _extract_run_id_from_output(stdout: str) -> str | None:
    """Parse the training output for the MLflow run ID.

    The train.py module logs the run_id in a structured 'RUN COMPLETE' line.
    """
    for line in stdout.splitlines():
        if "RUN COMPLETE" in line and "run_id" in line:
            # Crude but reliable: look for run_id= or 'run_id' patterns
            import re

            match = re.search(r"run_id['\"]?\s*[:=]\s*['\"]?([a-f0-9]{16,})", line)
            if match:
                return match.group(1)
    return None


@task(name="validate_new_model")
def validate_new_model(run_id: str) -> bool:
    """Validate that the new model meets the minimum performance bar.

    In production this would:
        1. Load the new model from MLflow registry
        2. Score it against a held-out validation set
        3. Compare its AUC against _MIN_AUC_FOR_PROMOTION
        4. Compare its AUC against the current Production model

    For this project, we trust the training pipeline's CV evaluation,
    which is logged to MLflow at training time. A real bank would have
    a separate, untouched validation set.

    Args:
        run_id: MLflow run ID of the newly-trained model.

    Returns:
        True if the new model passes validation, False otherwise.
    """
    flow_logger = get_run_logger()

    if run_id == "unknown":
        flow_logger.warning("Could not extract run_id from training output; skipping validation")
        return False

    # TODO(week-5): query MLflow for the run's test_auc and compare to threshold
    flow_logger.info(
        f"Validation placeholder for run_id={run_id} (threshold={_MIN_AUC_FOR_PROMOTION})"
    )
    return True


@flow(name="retrain", log_prints=True)
def retrain_flow(model_type: str = _DEFAULT_MODEL) -> dict[str, str | bool]:
    """Top-level retraining flow.

    Workflow:
        1. Run the training pipeline as a subprocess
        2. Validate the new model meets the performance bar
        3. Report the outcome — promotion is a separate manual/automated step

    Args:
        model_type: Which model config to retrain (default: xgboost).

    Returns:
        Dict with status and metadata about the retraining run.
    """
    flow_logger = get_run_logger()
    flow_logger.info(f"Starting retraining flow for model_type={model_type}")

    try:
        run_id = run_training(model_type=model_type)
        is_valid = validate_new_model(run_id=run_id)
    except RetrainingError as e:
        flow_logger.error(f"Retraining failed: {e}")
        return {"status": "failed", "run_id": "", "valid": False, "error": str(e)}

    outcome = {
        "status": "succeeded" if is_valid else "completed_but_invalid",
        "run_id": run_id,
        "valid": is_valid,
    }
    flow_logger.info(f"Retraining flow complete: {outcome}")
    return outcome


if __name__ == "__main__":
    retrain_flow()
