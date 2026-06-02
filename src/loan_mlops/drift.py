"""Evidently-based drift detection for production data monitoring.

Uses Evidently 0.7+ API. Compares production feature distributions against a
reference dataset (typically the training set). Flags features that have drifted
using statistical tests (KS for numerical, chi-squared for categorical) with
configurable significance thresholds.

The drift checks produce two outputs:
1. A structured DriftResult for programmatic decisions (e.g. trigger retraining)
2. An optional HTML report for human review

Typical use:
    >>> from loan_mlops.drift import detect_data_drift
    >>> result = detect_data_drift(reference_df, current_df)
    >>> if result.overall_drift_detected:
    ...     trigger_retraining()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Threshold above which we consider the overall dataset to be drifting.
DEFAULT_DRIFT_SHARE_THRESHOLD = 0.5

# Minimum sample size required for reliable drift detection.
MIN_SAMPLES_FOR_DRIFT = 100


@dataclass(frozen=True)
class DriftResult:
    """Immutable summary of a single drift check."""

    n_features_drifted: int
    n_features_total: int
    drift_share: float
    drifted_features: tuple[str, ...]
    overall_drift_detected: bool
    sample_size_reference: int
    sample_size_current: int


class DriftDetectionError(Exception):
    """Raised when drift detection cannot be performed reliably."""


def _validate_inputs(reference: pd.DataFrame, current: pd.DataFrame) -> None:
    """Validate inputs before running drift detection."""
    if reference.empty:
        raise DriftDetectionError("Reference dataset is empty")
    if current.empty:
        raise DriftDetectionError("Current dataset is empty")

    if len(reference) < MIN_SAMPLES_FOR_DRIFT:
        raise DriftDetectionError(
            f"Reference dataset has {len(reference)} rows; "
            f"need at least {MIN_SAMPLES_FOR_DRIFT} for reliable drift detection"
        )
    if len(current) < MIN_SAMPLES_FOR_DRIFT:
        raise DriftDetectionError(
            f"Current dataset has {len(current)} rows; "
            f"need at least {MIN_SAMPLES_FOR_DRIFT} for reliable drift detection"
        )

    ref_cols = set(reference.columns)
    cur_cols = set(current.columns)
    missing_in_current = ref_cols - cur_cols
    if missing_in_current:
        raise DriftDetectionError(
            f"Current dataset missing columns present in reference: {sorted(missing_in_current)}"
        )


def _parse_evidently_result(snapshot_dict: dict[str, Any]) -> tuple[int, int, float, list[str]]:
    """Extract drift metrics from Evidently 0.7+ snapshot structure.

    Evidently 0.7 returns:
    - First metric: DriftedColumnsCount with aggregate value.count and value.share
    - Following metrics: ValueDrift per column with value (drift score) and config.threshold

    A column is "drifted" when its value > threshold.

    Returns:
        (n_drifted, n_total, drift_share, drifted_feature_names)
    """
    try:
        metrics = snapshot_dict.get("metrics", [])
        if not metrics:
            raise DriftDetectionError("Evidently returned no metrics")

        n_drifted = 0
        n_total = 0
        drift_share = 0.0
        drifted_features: list[str] = []

        for metric in metrics:
            metric_name = metric.get("metric_name", "")

            # Aggregate drift count (first metric in the list)
            if "DriftedColumnsCount" in metric_name:
                value = metric.get("value", {})
                if isinstance(value, dict):
                    n_drifted = int(value.get("count", 0))
                    drift_share = float(value.get("share", 0.0))

            # Per-column drift detection
            elif "ValueDrift" in metric_name:
                config = metric.get("config", {})
                column = config.get("column", "")
                threshold = float(config.get("threshold", 0.1))
                value = metric.get("value", 0.0)

                if isinstance(value, (int, float)) and column:
                    n_total += 1
                    if float(value) > threshold:
                        drifted_features.append(column)

        # Sanity check: if aggregate count disagrees with per-column count, trust aggregate
        # since it's what Evidently uses for the overall drift decision
        return n_drifted, n_total, drift_share, sorted(drifted_features)

    except (KeyError, TypeError, ValueError) as e:
        raise DriftDetectionError(
            f"Unexpected Evidently snapshot structure (possibly version mismatch): {e}"
        ) from e


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_share_threshold: float = DEFAULT_DRIFT_SHARE_THRESHOLD,
) -> DriftResult:
    """Compare two datasets and detect feature distribution drift.

    Uses Evidently 0.7+ API with the DataDriftPreset which applies appropriate
    statistical tests per column dtype.

    Args:
        reference: The "known good" baseline (typically training data)
        current: The data to check for drift (typically recent production data)
        drift_share_threshold: Fraction of features that must drift for overall
            drift to be flagged. Must be in [0, 1].

    Returns:
        DriftResult capturing per-feature and aggregate drift.

    Raises:
        DriftDetectionError: If inputs fail validation or Evidently errors.
        ValueError: If drift_share_threshold is out of bounds.
    """
    if not 0.0 <= drift_share_threshold <= 1.0:
        raise ValueError(f"drift_share_threshold must be in [0, 1], got {drift_share_threshold}")

    _validate_inputs(reference, current)

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as e:
        raise DriftDetectionError(
            "Evidently is not installed or has incompatible version. "
            "Install with: uv add 'evidently>=0.7'"
        ) from e

    try:
        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=reference, current_data=current)
        snapshot_dict = snapshot.dict()
        n_drifted, n_total, drift_share, drifted_features = _parse_evidently_result(snapshot_dict)
    except Exception as e:
        if isinstance(e, DriftDetectionError):
            raise
        raise DriftDetectionError(f"Evidently drift detection failed: {e}") from e

    overall_drift = drift_share > drift_share_threshold

    logger.info(
        "Drift check complete",
        extra={
            "n_drifted": n_drifted,
            "n_total": n_total,
            "drift_share": round(drift_share, 4),
            "overall_drift_detected": overall_drift,
            "threshold": drift_share_threshold,
            "sample_size_reference": len(reference),
            "sample_size_current": len(current),
        },
    )

    return DriftResult(
        n_features_drifted=n_drifted,
        n_features_total=n_total,
        drift_share=drift_share,
        drifted_features=tuple(drifted_features),
        overall_drift_detected=overall_drift,
        sample_size_reference=len(reference),
        sample_size_current=len(current),
    )


def save_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Generate and save a full interactive HTML drift report."""
    _validate_inputs(reference, current)

    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as e:
        raise DriftDetectionError(
            "Evidently is not installed or has incompatible version. "
            "Install with: uv add 'evidently>=0.7'"
        ) from e

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=reference, current_data=current)
        snapshot.save_html(str(output_path))
    except Exception as e:
        raise DriftDetectionError(f"Failed to generate drift report: {e}") from e

    logger.info(
        "Saved drift report",
        extra={"path": str(output_path), "size_bytes": output_path.stat().st_size},
    )
    return output_path
