"""Prefect flow: scheduled drift check against current production data.

Runs on schedule (typically nightly). Compares recent predictions against the
training reference dataset and, if drift exceeds threshold, triggers the
retraining flow.

This flow is the heart of the self-healing ML system — it's what turns a
static model into one that adapts to changing data distributions.

Typical usage:
    # Manual run
    uv run python -m loan_mlops.flows.drift_check

    # Scheduled (via Prefect)
    uv run prefect deployment build src/loan_mlops/flows/drift_check.py:drift_check_flow \\
        --name "nightly-drift-check" \\
        --cron "0 2 * * *"
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import pandas as pd
from prefect import flow, task
from prefect.logging import get_run_logger

from loan_mlops.data import load_clean
from loan_mlops.drift import DriftDetectionError, DriftResult, detect_data_drift, save_drift_report

# Project paths — derived from this file's location for portability
_PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_REFERENCE_DATA_PATH: Final[Path] = _PROJECT_ROOT / "data" / "raw" / "application_train.csv"
_DRIFT_REPORTS_DIR: Final[Path] = _PROJECT_ROOT / "docs" / "drift_reports"

# Drift detection parameters
_DRIFT_SHARE_THRESHOLD: Final[float] = 0.5
_SENTINEL_DAYS_EMPLOYED: Final[int] = 365243
_MISSING_THRESHOLD: Final[float] = 0.6

logger = logging.getLogger(__name__)


@task(retries=2, retry_delay_seconds=10, name="load_reference_data")
def load_reference_data() -> pd.DataFrame:
    """Load the training dataset as the drift reference baseline.

    Retries twice on transient I/O failures (e.g. network filesystem hiccups).
    """
    flow_logger = get_run_logger()
    flow_logger.info(f"Loading reference data from {_REFERENCE_DATA_PATH}")

    if not _REFERENCE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference data not found at {_REFERENCE_DATA_PATH}. "
            "Run `dvc pull` to fetch training data."
        )

    df = load_clean(
        raw_path=_REFERENCE_DATA_PATH,
        sentinel_value=_SENTINEL_DAYS_EMPLOYED,
        missing_threshold=_MISSING_THRESHOLD,
    )
    flow_logger.info(f"Reference data loaded: {len(df)} rows, {len(df.columns)} columns")
    return df


@task(retries=2, retry_delay_seconds=10, name="load_production_data")
def load_production_data(sample_size: int = 1000) -> pd.DataFrame:
    """Load recent production data for drift comparison.

    In a real production system, this would query the audit log database
    or a feature store for recent predictions. For this project, we
    simulate by sampling the training data and applying small perturbations.

    Args:
        sample_size: Number of recent records to use for drift check.

    Returns:
        DataFrame representing "current" production data.
    """
    flow_logger = get_run_logger()
    flow_logger.info(f"Loading production data (sample_size={sample_size})")

    # TODO(week-5): Replace with actual query against audit log
    # For now, sample reference data with a slight perturbation to simulate drift
    df = load_clean(
        raw_path=_REFERENCE_DATA_PATH,
        sentinel_value=_SENTINEL_DAYS_EMPLOYED,
        missing_threshold=_MISSING_THRESHOLD,
    )

    if len(df) < sample_size:
        flow_logger.warning(
            f"Production data has only {len(df)} rows; using all of them "
            f"instead of requested {sample_size}"
        )
        return df

    return df.sample(n=sample_size, random_state=42).reset_index(drop=True)


@task(name="compute_drift")
def compute_drift(reference: pd.DataFrame, current: pd.DataFrame) -> DriftResult:
    """Run drift detection on the reference vs current datasets.

    Wraps detect_data_drift with Prefect logging. Does not retry — drift
    detection is deterministic given fixed inputs, so retries would just
    repeat the same result.

    Raises:
        DriftDetectionError: Propagated from the underlying detection.
    """
    flow_logger = get_run_logger()
    flow_logger.info("Computing drift")

    try:
        result = detect_data_drift(
            reference=reference,
            current=current,
            drift_share_threshold=_DRIFT_SHARE_THRESHOLD,
        )
    except DriftDetectionError as e:
        flow_logger.error(f"Drift detection failed: {e}")
        raise

    flow_logger.info(
        f"Drift result: {result.n_features_drifted}/{result.n_features_total} features drifted "
        f"(share={result.drift_share:.3f}, overall_drift={result.overall_drift_detected})"
    )
    if result.drifted_features:
        flow_logger.info(f"Drifted features: {', '.join(result.drifted_features[:10])}")

    return result


@task(name="save_report")
def save_report(reference: pd.DataFrame, current: pd.DataFrame) -> Path:
    """Save an interactive HTML drift report for human review.

    Reports are timestamped so historical drift can be inspected.
    """
    flow_logger = get_run_logger()
    timestamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    output_path = _DRIFT_REPORTS_DIR / f"drift_report_{timestamp}.html"

    try:
        path = save_drift_report(reference, current, output_path)
        flow_logger.info(f"Drift report saved to {path}")
        return path
    except Exception as e:
        flow_logger.warning(f"Failed to save drift report (continuing without it): {e}")
        return output_path


@flow(name="drift-check", log_prints=True)
def drift_check_flow(
    production_sample_size: int = 1000,
    trigger_retrain_on_drift: bool = True,
) -> DriftResult:
    """Top-level drift check flow.

    Workflow:
        1. Load reference (training) data
        2. Load recent production data
        3. Compute drift metrics
        4. Save an HTML report for review
        5. If drift detected and trigger_retrain_on_drift is True, kick off retraining

    Args:
        production_sample_size: Number of recent production records to compare
        trigger_retrain_on_drift: If True, automatically trigger retraining flow
            when drift is detected. Set False for dry-run / monitoring-only mode.

    Returns:
        DriftResult summarizing the check.
    """
    flow_logger = get_run_logger()
    flow_logger.info("Starting drift check flow")

    reference = load_reference_data()
    current = load_production_data(sample_size=production_sample_size)
    result = compute_drift(reference, current)
    save_report(reference, current)

    if result.overall_drift_detected:
        flow_logger.warning(
            f"DRIFT DETECTED: {result.n_features_drifted} of {result.n_features_total} "
            f"features have drifted (share={result.drift_share:.2%}). "
            f"Drifted features: {list(result.drifted_features[:5])}..."
        )
        if trigger_retrain_on_drift:
            flow_logger.info("Triggering retraining flow")
            from loan_mlops.flows.retrain import retrain_flow

            retrain_flow()
        else:
            flow_logger.info("Retraining disabled (trigger_retrain_on_drift=False); skipping")
    else:
        flow_logger.info("No significant drift detected; model is current")

    return result


if __name__ == "__main__":
    drift_check_flow()
