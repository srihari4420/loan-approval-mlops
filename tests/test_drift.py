"""Tests for drift detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from loan_mlops.drift import (
    DriftDetectionError,
    detect_data_drift,
)


@pytest.fixture
def reference_data() -> pd.DataFrame:
    """Generate a stable reference dataset."""
    rng = np.random.RandomState(42)
    n = 500
    return pd.DataFrame(
        {
            "num_1": rng.randn(n),
            "num_2": rng.randn(n) * 10,
            "cat_1": rng.choice(["A", "B", "C"], size=n),
        }
    )


def test_no_drift_when_data_identical(reference_data: pd.DataFrame) -> None:
    """Same data on both sides should produce minimal drift."""
    result = detect_data_drift(reference_data, reference_data.copy())
    assert result.drift_share < 0.1, f"Expected minimal drift, got {result.drift_share}"
    assert not result.overall_drift_detected


def test_drift_detected_when_data_shifted(reference_data: pd.DataFrame) -> None:
    """Shifting numeric columns by 3x should trigger drift in the aggregate count."""
    current = reference_data.copy()
    current["num_1"] = current["num_1"] * 3 + 10
    current["num_2"] = current["num_2"] * 3 + 50

    result = detect_data_drift(reference_data, current)
    # Aggregate count is the authoritative drift indicator
    assert result.n_features_drifted >= 2, (
        f"Expected at least 2 drifted features, got {result.n_features_drifted}"
    )
    assert result.drift_share > 0.5, f"Expected drift share > 50%, got {result.drift_share}"


def test_empty_reference_raises_error(reference_data: pd.DataFrame) -> None:
    """Empty reference should raise DriftDetectionError."""
    empty = pd.DataFrame(columns=reference_data.columns)
    with pytest.raises(DriftDetectionError, match="empty"):
        detect_data_drift(empty, reference_data)


def test_too_small_dataset_raises_error(reference_data: pd.DataFrame) -> None:
    """Dataset below MIN_SAMPLES_FOR_DRIFT should raise."""
    tiny = reference_data.head(50)
    with pytest.raises(DriftDetectionError, match="rows"):
        detect_data_drift(tiny, reference_data)


def test_missing_columns_in_current_raises_error(reference_data: pd.DataFrame) -> None:
    """Current data missing columns from reference should raise."""
    current = reference_data.drop(columns=["cat_1"])
    with pytest.raises(DriftDetectionError, match="missing columns"):
        detect_data_drift(reference_data, current)


def test_threshold_out_of_bounds_raises_error(reference_data: pd.DataFrame) -> None:
    """Invalid threshold should raise ValueError."""
    with pytest.raises(ValueError, match="threshold"):
        detect_data_drift(reference_data, reference_data, drift_share_threshold=1.5)


def test_drift_result_is_immutable(reference_data: pd.DataFrame) -> None:
    """DriftResult is frozen — attempts to modify should fail."""
    result = detect_data_drift(reference_data, reference_data.copy())
    with pytest.raises(AttributeError):  # frozen dataclass
        result.drift_share = 0.99  # type: ignore[misc]
