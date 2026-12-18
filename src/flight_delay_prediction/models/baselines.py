"""Constant and linear baselines for the three Set A prediction tasks."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..data.fixture import SET_A_COLUMNS

CATEGORICAL = ("carrier_dot_id", "origin", "destination", "scheduled_departure_hhmm")
NUMERIC = ("scheduled_elapsed_minutes", "distance_miles")
assert set(CATEGORICAL) | set(NUMERIC) == set(SET_A_COLUMNS)

TASKS = {
    "cancellation": {"kind": "classification", "eligible": "cancellation_eligible", "target": "cancelled"},
    "delay_15": {"kind": "classification", "eligible": "delay_eligible", "target": "delay_15_target"},
    "delay_minutes": {
        "kind": "regression", "eligible": "delay_eligible",
        "target": "nonnegative_delay_target_minutes",
    },
}


def model_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only the allowlisted inputs. Carrier IDs are categories, not numbers."""
    inputs = frame[list(SET_A_COLUMNS)].copy()
    inputs["carrier_dot_id"] = inputs["carrier_dot_id"].astype(str)
    return inputs


def make_preprocessor(train_inputs: pd.DataFrame) -> tuple[ColumnTransformer, list[str]]:
    """Build the linear preprocessor and report numeric columns with no finite training value."""
    omitted = [name for name in NUMERIC if not np.isfinite(train_inputs[name].to_numpy(float)).any()]
    numeric = [name for name in NUMERIC if name not in omitted]
    transformers = [("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL))]
    if numeric:
        transformers.append((
            "numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric,
        ))
    return ColumnTransformer(transformers), omitted


class ConstantClassifier:
    """Training prevalence for scores and the training majority class for decisions."""

    def fit(self, y):
        y = np.asarray(y, dtype=int)
        self.prevalence_ = float(y.mean())
        # A tie goes to class 0.
        self.majority_class_ = int(self.prevalence_ > 0.5)
        return self

    def scores(self, size: int) -> np.ndarray:
        return np.full(size, self.prevalence_)

    def decisions(self, size: int) -> np.ndarray:
        return np.full(size, float(self.majority_class_))


class MedianRegressor:
    def fit(self, y):
        self.median_ = float(np.median(np.asarray(y, dtype=float)))
        return self

    def predict(self, size: int) -> np.ndarray:
        return np.full(size, self.median_)


def fit_logistic(train_inputs, y) -> tuple[Pipeline, list[str]]:
    preprocessor, omitted = make_preprocessor(train_inputs)
    model = Pipeline([
        ("preprocess", preprocessor),
        # The defaults are the protocol's L2 penalty with C = 1 (alpha = 1 in newer
        # scikit-learn) and no class weights.
        ("model", LogisticRegression(max_iter=300)),
    ])
    return model.fit(train_inputs, np.asarray(y, dtype=int)), omitted


def fit_linear(train_inputs, y) -> tuple[Pipeline, list[str]]:
    preprocessor, omitted = make_preprocessor(train_inputs)
    model = Pipeline([("preprocess", preprocessor), ("model", LinearRegression())])
    return model.fit(train_inputs, np.asarray(y, dtype=float)), omitted


def positive_scores(model: Pipeline, inputs) -> np.ndarray:
    return model.predict_proba(inputs)[:, 1]


def clipped_predictions(model: Pipeline, inputs) -> np.ndarray:
    return np.clip(model.predict(inputs), 0.0, None)
