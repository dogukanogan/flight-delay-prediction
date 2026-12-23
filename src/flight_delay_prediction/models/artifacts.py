"""Persist boosted models and verify trusted development or freeze bundles."""

import hashlib
import io
import json
import math
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from ..data.fixture import SET_A_COLUMNS
from .baselines import TASKS
from .boosted import CATEGORICAL, FAMILIES, BoostedEncoder, predict

SCHEMA_VERSION = 1


def save_model(root, task, family, encoder, model, feature_set, *, frozen=False):
    """Write inside the caller's private staging directory, never over an existing file."""
    if task not in TASKS or family not in FAMILIES:
        raise ValueError("Unsupported task or family.")
    relative = Path("models") / (f"{task}.joblib" if frozen else f"{family}/{task}.joblib")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "task": task, "kind": TASKS[task]["kind"], "family": family,
        "encoder": encoder, "model": model, "extra_columns": list(encoder.extra_columns),
        "feature_set": feature_set,
    }
    with path.open("xb") as stream:
        joblib.dump(bundle, stream)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "model_file": relative.as_posix(), "model_sha256": digest, "model_version": digest,
        "encoded_columns": _encoded_columns(encoder, family),
    }


def _encoded_columns(encoder, family):
    # Obtain the actual output order from the fitted transformation, without scoring a row.
    empty = pd.DataFrame(columns=[*SET_A_COLUMNS, *encoder.extra_columns])
    return encoder.transform(empty, family).columns.tolist()


def artifact_metadata(run_id, extra):
    return {
        "artifact_schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "allowlist": {"schedule": list(SET_A_COLUMNS), "added_numeric": list(extra)},
        "serialization": {"joblib": joblib.__version__, "pandas": pd.__version__},
    }


@dataclass(frozen=True)
class LoadedModel:
    run_id: str
    model_version: str
    task: str
    family: str
    feature_set: str
    encoder: BoostedEncoder
    model: object
    calibrator: dict | None
    threshold: float | None

    def predict(self, inputs: pd.DataFrame):
        """Return the selected probability or clipped minutes, without fitting."""
        encoded = self.encoder.transform(inputs, self.family)
        scores = predict(self.model, TASKS[self.task]["kind"], encoded)
        if self.calibrator is not None:
            from .freeze import apply_sigmoid

            return apply_sigmoid(self.calibrator, scores)
        return scores


def _verified_bytes(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}.")
    return data


def _validate_versions(manifest, family, frozen):
    build = manifest["code" if frozen else "build"]
    packages = build["packages"] if frozen else build
    if build["python"].split(".")[:2] != platform.python_version().split(".")[:2]:
        raise ValueError("Incompatible Python version.")
    for name in (family, "numpy", "scikit_learn"):
        if packages[name] != version(name):
            raise ValueError(f"Incompatible {name} version.")
    for name, expected in manifest.get("serialization", {}).items():
        if version(name) != expected:
            raise ValueError(f"Incompatible {name} version.")
    if frozen and packages["pandas"] != pd.__version__:
        raise ValueError("Incompatible pandas version.")


def _policy(entry, kind):
    mode = entry.get("scores_used", "raw")
    threshold = entry.get("threshold")
    calibrator = entry.get("calibrator")
    if mode not in ("raw", "calibrated"):
        raise ValueError("Unknown score policy.")
    if kind == "regression" and (threshold is not None or calibrator is not None or mode != "raw"):
        raise ValueError("Classifier policy on regression model.")
    if threshold is not None and (isinstance(threshold, bool) or not 0 <= threshold <= 1):
        raise ValueError("Invalid decision threshold.")
    if mode == "calibrated":
        if not calibrator or not all(math.isfinite(calibrator[k]) for k in ("intercept", "slope")):
            raise ValueError("Missing or invalid sigmoid calibrator.")
        return calibrator, threshold
    return None, threshold


def load_model(manifest_path: Path, task: str, *, trusted_manifest_sha256: str,
               family: str | None = None) -> LoadedModel:
    """Only accept a manifest digest obtained independently from a trusted producer.

    Joblib can execute code. Never derive the trust pin from an untrusted download.
    """
    manifest = json.loads(_verified_bytes(manifest_path, trusted_manifest_sha256))
    if task not in TASKS or not isinstance(manifest, dict):
        raise ValueError("Invalid task or manifest.")
    frozen = "code" in manifest and "selection_rule" in manifest
    legacy = frozen and "artifact_schema_version" not in manifest and "serialization" not in manifest
    if not legacy and manifest.get("artifact_schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported artifact schema or training run without saved models.")
    try:
        entry = manifest["tasks"][task]
        if frozen:
            if family is not None and entry["family"] != family:
                raise ValueError("Family differs from frozen selection.")
            family = entry["family"]
        else:
            if family is None:
                raise ValueError("Select a family for a development run.")
            entry = entry["families"][family]
        if family not in FAMILIES:
            raise ValueError("Unsupported model family.")
        run_id = entry["run"] if legacy else manifest["run_id"]
        digest = entry["model_sha256"]
        if not legacy and (entry["model_version"] != digest or
                           set(manifest["serialization"]) != {"pandas", "joblib"}):
            raise ValueError("Incompatible serialization metadata.")
        feature_set = manifest["feature_set"]
        schema = manifest["allowlist"]
        extra = schema["added_numeric"]
        columns = [*SET_A_COLUMNS, *extra]
        if (schema["schedule"] != list(SET_A_COLUMNS) or not isinstance(extra, list)
                or len(columns) != len(set(columns)) or not all(isinstance(c, str) for c in columns)
                or feature_set not in ("A", "B", "C", "A+C", "D") or (feature_set == "A") != (not extra)):
            raise ValueError("Incompatible feature schema.")
        if not (isinstance(run_id, str) and run_id and entry["best_params"]
                and manifest["dataset"]["label_manifest_sha256"]
                and manifest["training"] and manifest["windows"] and isinstance(manifest["seed"], int)):
            raise ValueError("Incomplete training metadata.")
        if not frozen and not (manifest["validation"] and manifest["tuning"] and manifest["encoding"]):
            raise ValueError("Incomplete development metadata.")
        _validate_versions(manifest, family, frozen)
        kind = TASKS[task]["kind"]
        calibrator, threshold = _policy(entry, kind)
        root = manifest_path.parent.resolve()
        path = (root / entry["model_file"]).resolve()
        if not path.is_relative_to(root) or Path(entry["model_file"]).is_absolute():
            raise ValueError("Model path escapes the artifact directory.")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid artifact manifest for {task}: {error}") from error

    # Deserialize only the verified bytes, even if the path changes.
    bundle = joblib.load(io.BytesIO(_verified_bytes(path, digest)))
    expected = {"task": task, "kind": kind, "family": family, "feature_set": feature_set,
                "extra_columns": extra}
    if not isinstance(bundle, dict) or any(bundle.get(k) != v for k, v in expected.items()):
        raise ValueError("Model bundle differs from manifest.")
    encoder, model = bundle.get("encoder"), bundle.get("model")
    method = "predict_proba" if kind == "classification" else "predict"
    if (not isinstance(encoder, BoostedEncoder) or set(getattr(encoder, "levels_", {})) != set(CATEGORICAL)
            or list(encoder.extra_columns) != extra or not callable(getattr(model, method, None))
            or type(model).__module__.split(".")[0] != family):
        raise ValueError("Incompatible estimator or encoder.")
    encoded = _encoded_columns(encoder, family)
    fitted_columns = getattr(model, "feature_names_in_", None)
    if fitted_columns is None:
        fitted_columns = getattr(model, "feature_names_", None)
    if fitted_columns is not None and list(fitted_columns) != encoded:
        raise ValueError("Estimator and encoder feature order differ.")
    if not legacy and entry.get("encoded_columns") != encoded:
        raise ValueError("Encoded feature order differs from manifest.")
    return LoadedModel(run_id, digest, task, family, feature_set, encoder, model, calibrator, threshold)
