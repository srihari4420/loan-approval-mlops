"""Loaded models, expected columns, and shared resources.

Champion loads from the MLflow registry by default. Falls back to the local
joblib file if the registry is unreachable — keeps the API serving even when
MLflow has hiccups."""

from __future__ import annotations

import logging
from functools import lru_cache

from sklearn.pipeline import Pipeline

from loan_mlops.api.settings import get_settings
from loan_mlops.model import load_model

logger = logging.getLogger(__name__)


@lru_cache
def get_champion() -> Pipeline:
    s = get_settings()
    try:
        from loan_mlops.tracking import configure, load_from_registry

        configure(s.mlflow_tracking_uri)
        logger.info(
            "Loading champion from MLflow registry",
            extra={"model_name": s.registered_model_name, "stage": s.model_stage},
        )
        return load_from_registry(s.registered_model_name, s.model_stage)
    except Exception as e:
        logger.warning(
            "Registry load failed, falling back to local file",
            extra={"error": str(e)},
        )
        return load_model(model_dir=s.models_dir, name=s.model_name)


@lru_cache
def get_challenger() -> Pipeline | None:
    s = get_settings()
    if not s.challenger_model_name:
        return None
    try:
        logger.info(
            "Loading challenger model",
            extra={"model_name": s.challenger_model_name},
        )
        return load_model(model_dir=s.models_dir, name=s.challenger_model_name)
    except FileNotFoundError:
        logger.warning(
            "Challenger model not found, disabling",
            extra={"model_name": s.challenger_model_name},
        )
        return None


@lru_cache
def get_expected_columns() -> tuple[str, ...]:
    """Champion's expected columns. Challenger uses the same preprocessor in our setup."""
    pipeline = get_champion()
    pre = pipeline.named_steps["preprocessor"]
    cols: list[str] = []
    for _, _, columns in pre.transformers_:
        cols.extend(columns)
    return tuple(cols)


# Keep `get_model` as an alias so existing /predict callers still work
get_model = get_champion
