"""Serve the Set D delay models on top of a Set C inference service."""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from ..data.full_history import SET_D_INPUTS
from .artifacts import _verified_bytes, load_model
from .inference import InferenceService, Prediction, _number
from .train_boosted import delay_task_names


class PreviousLegService:
    """Delay scores come from Set D when the previous leg is linked, everything else from the base."""

    def __init__(self, base: InferenceService, manifest_path: Path, *, trusted_manifest_sha256: str):
        manifest = json.loads(_verified_bytes(Path(manifest_path), trusted_manifest_sha256))
        if base.feature_set != "C" or manifest.get("feature_set") != "D":
            raise ValueError("Set D models sit on top of a Set C service.")
        if manifest["dataset"]["label_manifest_sha256"] != base.dataset_hash:
            raise ValueError("Set D models come from a different label manifest.")
        if manifest["allowlist"]["added_numeric"] != [*base.extra, *SET_D_INPUTS]:
            raise ValueError("Set D inputs do not extend the base inputs.")
        self.base = base
        self.version = trusted_manifest_sha256
        self.models = {task: load_model(Path(manifest_path), task, trusted_manifest_sha256=trusted_manifest_sha256)
                       for task in delay_task_names()}

    def predict(self, row: Mapping, *, weather: Mapping | None = None, context: Mapping | None = None,
                prior: Mapping | None = None) -> Prediction:
        result = self.base.predict(row, weather=weather, context=context)
        if prior is None or result.fallback_used or prior.get("prior_link") != 1:
            return result
        if prior.get("flight_id") != result.flight_id:
            raise ValueError("prior flight_id does not match the schedule.")
        if set(prior) - {"flight_id", "prior_link", "split", "service_month", *SET_D_INPUTS}:
            raise ValueError("Unexpected prior-leg columns.")
        _, frame, _, _ = self.base.prepare(row, weather=weather, context=context)
        for name in SET_D_INPUTS:
            frame[name] = _number(prior.get(name), name, nullable=True)
        scores = {task: float(model.predict(frame)[0]) for task, model in self.models.items()}
        thresholds = dict(result.thresholds, delay_15=self.models["delay_15"].threshold)
        calibrated = dict(result.calibrated, delay_15=self.models["delay_15"].calibrator is not None)
        return replace(
            result, delay_15_probability_if_operated=scores["delay_15"],
            delay_minutes_if_operated=scores["delay_minutes"], feature_set="D", feature_path="set_d",
            model_version=f"{result.model_version}+{self.version}", thresholds=thresholds, calibrated=calibrated,
            families=dict(result.families, **{task: model.family for task, model in self.models.items()}))
