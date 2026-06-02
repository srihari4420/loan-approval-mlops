"""Manual trigger for the drift check flow.

Usage:
    uv run python scripts/run_drift_check.py
    uv run python scripts/run_drift_check.py --sample-size 5000
    uv run python scripts/run_drift_check.py --no-retrain
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure src is on path when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loan_mlops.flows.drift_check import drift_check_flow


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a drift check against current production data."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=1000,
        help="Number of recent production records to sample (default: 1000)",
    )
    parser.add_argument(
        "--no-retrain",
        action="store_true",
        help="Skip automatic retraining trigger even if drift is detected",
    )
    args = parser.parse_args()

    result = drift_check_flow(
        production_sample_size=args.sample_size,
        trigger_retrain_on_drift=not args.no_retrain,
    )

    print("\nDrift summary:")
    print(f"  Features drifted: {result.n_features_drifted} / {result.n_features_total}")
    print(f"  Drift share: {result.drift_share:.2%}")
    print(f"  Overall drift detected: {result.overall_drift_detected}")

    return 1 if result.overall_drift_detected else 0


if __name__ == "__main__":
    sys.exit(main())
