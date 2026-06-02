"""Optuna-based hyperparameter search for XGBoost.

Runs N trials, each one a small cross-validation, picks the best params by mean CV AUC.
Uses TPE sampler — Bayesian-ish, much better than grid/random for tabular ML."""

from __future__ import annotations

import logging
from typing import Any

import optuna
import pandas as pd
from optuna.trial import Trial
from sklearn.model_selection import StratifiedKFold, cross_val_score

from loan_mlops.model import build_pipeline

logger = logging.getLogger(__name__)


def _suggest_xgb_params(trial: Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 1.0, log=True),
        "tree_method": "hist",
        "eval_metric": "auc",
    }


def search(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 30,
    cv_folds: int = 3,
    random_state: int = 42,
) -> optuna.Study:
    """Run Optuna search. 3-fold CV inside each trial (faster than 5)."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    def objective(trial: Trial) -> float:
        params = _suggest_xgb_params(trial)
        pipeline = build_pipeline(
            X,
            y,
            model_type="xgboost",
            model_params=params,
            random_state=random_state,
        )
        scores = cross_val_score(pipeline, X, y, cv=skf, scoring="roc_auc", n_jobs=-1)
        mean = float(scores.mean())
        trial.set_user_attr("cv_std", float(scores.std()))
        return mean

    study = optuna.create_study(
        direction="maximize",
        study_name="xgb_search",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    logger.info(
        "Starting Optuna search",
        extra={"n_trials": n_trials, "cv_folds": cv_folds},
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    logger.info(
        "Search complete",
        extra={"best_auc": study.best_value, "n_trials": len(study.trials)},
    )
    return study
