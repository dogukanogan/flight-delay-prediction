"""Native tree SHAP over exactly the fitted model's encoded features."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from .artifacts import LoadedModel, _encoded_columns
from .baselines import TASKS

# Native implementations use different floating-point accumulation orders.
ATOL = 2e-4
RTOL = 2e-5
STRATEGIES = {
    "catboost": "CatBoost ShapValues (tree path dependent)",
    "xgboost": "XGBoost exact pred_contribs (tree path dependent)",
    "lightgbm": "LightGBM pred_contrib (tree path dependent)",
}


@dataclass(frozen=True)
class Explanation:
    task: str
    family: str
    feature_set: str
    run_id: str
    model_version: str
    strategy: str
    scale: str
    features: pd.DataFrame
    contributions: np.ndarray
    expected: np.ndarray
    raw_output: np.ndarray
    prediction: np.ndarray
    calibrated: bool
    fallback_used: bool = False
    missing_weather: bool | None = None
    stale_weather: bool | None = None


def explain_model(model: LoadedModel, inputs: pd.DataFrame, *, archived=None) -> Explanation:
    """Explain native margins or unclipped minutes, never a postprocessed score.

    Tree-path reference distributions are stored in the fitted trees. No new
    background data, estimator fitting or calibration is required.
    """
    if model.task not in TASKS or model.family not in STRATEGIES:
        raise ValueError("No supported native TreeSHAP strategy for this artifact.")
    if not isinstance(inputs, pd.DataFrame) or inputs.empty or not inputs.columns.is_unique:
        raise ValueError("Expected a nonempty feature frame with unique columns.")
    from ..data.fixture import SET_A_COLUMNS

    required = [*SET_A_COLUMNS, *model.encoder.extra_columns]
    if set(inputs.columns) != set(required):
        raise ValueError("Explanation inputs differ from the fitted feature schema.")
    encoded = model.encoder.transform(inputs[required], model.family)
    if list(encoded.columns) != _encoded_columns(model.encoder, model.family):
        raise ValueError("Encoded feature order differs from artifact.")
    classifier = TASKS[model.task]["kind"] == "classification"
    estimator = model.model
    try:
        if model.family == "catboost":
            from catboost import Pool

            pool = Pool(encoded, cat_features=estimator.get_cat_feature_indices())
            values = estimator.get_feature_importance(pool, type="ShapValues", thread_count=1)
            if archived is None:
                raw = estimator.predict(pool, prediction_type="RawFormulaVal", thread_count=1)
        elif model.family == "xgboost":
            from xgboost import DMatrix

            booster = estimator.get_booster()
            matrix = DMatrix(encoded, enable_categorical=True, nthread=1)
            values = booster.predict(matrix, pred_contribs=True, approx_contribs=False)
            if archived is None:
                raw = estimator.predict(encoded, output_margin=True)
        else:
            values = estimator.predict(encoded, pred_contrib=True, num_threads=1)
            if archived is None:
                raw = estimator.predict(encoded, raw_score=True, num_threads=1)
    except (ValueError, RuntimeError, TypeError, ImportError) as exc:
        raise ValueError(f"Native TreeSHAP unavailable for {model.family}/{model.task}: {exc}") from exc

    # Binary classifiers supported by these libraries expose one positive-class
    # margin. Refuse multiclass or multi-output arrays instead of flattening them.
    values = np.asarray(values, dtype=float)
    if archived is not None:
        # Only request contributions for archived rows. Check the sum against
        # the saved value through the existing link, calibration and clipping.
        raw = values.sum(axis=1)
    raw = np.asarray(raw, dtype=float)
    if values.shape != (len(encoded), len(encoded.columns) + 1) or raw.shape != (len(encoded),):
        raise ValueError("Unsupported SHAP shape. Expected one scalar output per flight.")
    if not np.isfinite(values).all() or not np.isfinite(raw).all():
        raise ValueError("Nonfinite native SHAP values or margins.")
    if archived is None:
        if not np.allclose(values.sum(axis=1), raw, atol=ATOL, rtol=RTOL):
            raise ValueError("SHAP contributions fail additive reconstruction.")
        # Check that the margin has the expected link and is the one used by inference.
        offline = estimator.predict_proba(encoded)[:, 1] if classifier else estimator.predict(encoded)
        if not np.allclose(expit(raw) if classifier else raw, offline, atol=ATOL, rtol=RTOL):
            raise ValueError("Unsupported native output link or prediction mismatch.")
        prediction = np.asarray(model.predict(inputs[required]), dtype=float)
    else:
        from .freeze import apply_sigmoid

        prediction = np.asarray(archived, dtype=float)
        linked = expit(raw) if classifier else np.maximum(raw, 0)
        if model.calibrator is not None:
            linked = apply_sigmoid(model.calibrator, linked)
        if prediction.shape != raw.shape or not np.allclose(linked, prediction, atol=ATOL, rtol=RTOL):
            raise ValueError("SHAP contributions do not reconstruct the archived score.")
    if prediction.shape != raw.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid postprocessed prediction.")
    return Explanation(model.task, model.family, model.feature_set, model.run_id,
                       model.model_version, STRATEGIES[model.family],
                       "log-odds" if classifier else "unclipped delay minutes",
                       encoded, values[:, :-1], values[:, -1], raw, prediction,
                       model.calibrator is not None)


def explain_flight(service, task, row, *, weather=None, context=None, prior=None) -> Explanation:
    """Reuse validated inference routing, including schedule-only fallback."""
    from dataclasses import replace

    if task not in TASKS:
        raise ValueError(f"Unknown explanation task: {task}")
    model, frame, fallback, missing, stale = service.prepare_task(
        task, row, weather=weather, context=context, prior=prior)
    explanation = explain_model(model, frame)
    return replace(explanation, fallback_used=fallback,
                   missing_weather=missing, stale_weather=stale)
