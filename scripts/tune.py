"""Run Optuna hyperparameter search and optionally register the best model.

Usage:
    uv run python scripts/tune.py --n-trials 30
    uv run python scripts/tune.py --n-trials 30 --register
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from loan_mlops import tracking
from loan_mlops.data import load_clean
from loan_mlops.features import split_xy
from loan_mlops.logging_setup import setup_logging
from loan_mlops.model import build_pipeline, cross_validate, evaluate, save_model
from loan_mlops.tuning import search

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--register", action="store_true", help="Register the best model")
    args = parser.parse_args()

    setup_logging()
    df = load_clean(
        raw_path=ROOT / "data/raw/application_train.csv",
        sentinel_value=365243,
        missing_threshold=0.6,
    )
    X, y = split_xy(df, target_col="TARGET", id_col="SK_ID_CURR")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    study = search(X_train, y_train, n_trials=args.n_trials)

    best_params = study.best_params
    print(f"\nBest CV AUC: {study.best_value:.4f}")
    print(f"Best params: {best_params}")

    # Train final model on best params, full training set
    final = build_pipeline(
        X_train,
        y_train,
        model_type="xgboost",
        model_params={**best_params, "tree_method": "hist", "eval_metric": "auc"},
        random_state=42,
    )
    cv_results = cross_validate(final, X_train, y_train, cv_folds=5)
    final.fit(X_train, y_train)
    test_metrics = evaluate(final, X_test, y_test)

    save_model(final, output_dir=ROOT / "models", name="xgboost_tuned")

    if args.register:
        tracking.configure(tracking_uri=(ROOT / "mlruns").as_uri())
        run_id = tracking.log_run(
            pipeline=final,
            params=best_params,
            cv_results=cv_results,
            test_metrics=test_metrics,
            model_type="xgboost",
            register_as="loan_default_classifier",
        )
        print(f"Registered as new version. Run: {run_id}")


if __name__ == "__main__":
    main()
