"""Serve the Set D delay models on top of a Set C inference service."""

import json
from collections.abc import Mapping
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

    def _linked(self, prior, flight_id, fallback):
        if prior is None or fallback:
            return False
        if not isinstance(prior, Mapping) or prior.get("flight_id") != flight_id:
            raise ValueError("prior flight_id does not match the schedule.")
        if set(prior) - {"flight_id", "prior_link", "split", "service_month", *SET_D_INPUTS}:
            raise ValueError("Unexpected prior-leg columns.")
        if prior.get("prior_link") not in (0, 1):
            raise ValueError("Invalid prior_link flag.")
        return prior["prior_link"] == 1

    @staticmethod
    def _extend(frame, prior):
        for name in SET_D_INPUTS:
            if name not in prior:
                raise ValueError(f"Missing prior-leg field: {name}")
            frame[name] = _number(prior[name], name, nullable=True)
        return frame

    def prepare_task(self, task, row, *, weather=None, context=None, prior=None):
        model, frame, fallback, missing, stale = self.base.prepare_task(
            task, row, weather=weather, context=context)
        if task in self.models and self._linked(prior, row["flight_id"], fallback):
            model = self.models[task]
            frame = self._extend(frame, prior)
        return model, frame, fallback, missing, stale

    def predict(self, row: Mapping, *, weather: Mapping | None = None, context: Mapping | None = None,
                prior: Mapping | None = None) -> Prediction:
        selected, frame, missing, stale = self.base.prepare(row, weather=weather, context=context)
        linked = self._linked(prior, row["flight_id"], selected is not self.base)
        extended = self._extend(frame.copy(), prior) if linked else None
        return self.base._predict_prepared(row, selected, frame, missing, stale,
                                           delays=self if linked else None, extended=extended)
