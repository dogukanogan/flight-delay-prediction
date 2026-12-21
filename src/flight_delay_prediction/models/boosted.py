"""CatBoost, LightGBM, and XGBoost models with matched search spaces."""

import numpy as np
import pandas as pd

CATEGORICAL = ("carrier_dot_id", "origin", "destination")
UNSEEN = "__unseen__"
FAMILIES = ("catboost", "lightgbm", "xgboost")


class BoostedEncoder:
    """Encode the allowlisted Set A inputs for tree models.

    Carrier and airport codes are categorical, with levels fixed on the fitting
    rows. Unseen levels become missing (LightGBM, XGBoost) or a reserved level
    (CatBoost). HHMM becomes minutes after midnight, a monotone transformation
    of the same allowlisted input.
    """

    def __init__(self, extra_columns: tuple[str, ...] = ()):
        self.extra_columns = tuple(extra_columns)

    def fit(self, inputs: pd.DataFrame) -> "BoostedEncoder":
        self.levels_ = {name: sorted(inputs[name].astype(str).unique()) for name in CATEGORICAL}
        return self

    def transform(self, inputs: pd.DataFrame, family: str) -> pd.DataFrame:
        frame = pd.DataFrame(index=inputs.index)
        for name in CATEGORICAL:
            values = inputs[name].astype(str)
            if family == "catboost":
                frame[name] = values.where(values.isin(self.levels_[name]), UNSEEN)
            else:
                known = values.where(values.isin(self.levels_[name]))
                frame[name] = pd.Categorical(known, categories=self.levels_[name])
        hhmm = inputs["scheduled_departure_hhmm"].astype(str)
        frame["minute_of_day"] = hhmm.str[:2].astype(int) * 60 + hhmm.str[2:].astype(int)
        frame["scheduled_elapsed_minutes"] = inputs["scheduled_elapsed_minutes"].astype(float)
        frame["distance_miles"] = inputs["distance_miles"].astype(float)
        for name in self.extra_columns:  # numeric Set B columns, missing values stay NaN
            frame[name] = inputs[name].astype(float)
        return frame


def suggest_params(family: str, trial) -> dict:
    """Search spaces of comparable size: learning rate, tree size, leaf size, L2, rounds."""
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
        "l2": trial.suggest_float("l2", 1e-3, 10.0, log=True),
    }
    if family == "catboost":
        params["depth"] = trial.suggest_int("depth", 4, 8)
    elif family == "lightgbm":
        params["num_leaves"] = trial.suggest_int("num_leaves", 15, 255, log=True)
        params["min_child_samples"] = trial.suggest_int("min_child_samples", 20, 200, log=True)
    else:
        params["max_depth"] = trial.suggest_int("max_depth", 4, 10)
        params["min_child_weight"] = trial.suggest_float("min_child_weight", 1.0, 50.0, log=True)
    return params


def make_model(family: str, kind: str, params: dict, seed: int, objective: str = "squared"):
    """Build a classifier or a regressor. No class weights are used.

    Regressors use squared error by default. objective="absolute" trains on absolute
    error instead, which targets the conditional median and the MAE metric.
    """
    classifier = kind == "classification"
    absolute = not classifier and objective == "absolute"
    if objective not in ("squared", "absolute"):
        raise ValueError(f"Unknown regression objective {objective!r}.")
    if family == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor

        return (CatBoostClassifier if classifier else CatBoostRegressor)(
            iterations=params["n_estimators"], learning_rate=params["learning_rate"],
            depth=params["depth"], l2_leaf_reg=params["l2"],
            loss_function="Logloss" if classifier else ("MAE" if absolute else "RMSE"),
            cat_features=list(CATEGORICAL), random_seed=seed, verbose=0, allow_writing_files=False,
        )
    if family == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        return (LGBMClassifier if classifier else LGBMRegressor)(
            n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
            num_leaves=params["num_leaves"], min_child_samples=params["min_child_samples"],
            reg_lambda=params["l2"], random_state=seed, verbosity=-1,
            **({"objective": "l1"} if absolute else {}),
        )
    from xgboost import XGBClassifier, XGBRegressor

    return (XGBClassifier if classifier else XGBRegressor)(
        n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
        max_depth=params["max_depth"], min_child_weight=params["min_child_weight"],
        reg_lambda=params["l2"], tree_method="hist", enable_categorical=True,
        random_state=seed, verbosity=0,
        **({"objective": "reg:absoluteerror"} if absolute else {}),
    )


def predict(model, kind: str, features: pd.DataFrame) -> np.ndarray:
    if kind == "classification":
        return model.predict_proba(features)[:, 1]
    return np.clip(model.predict(features), 0.0, None)
