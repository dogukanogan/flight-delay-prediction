"""Read-only verification of the four shared bundles against the signed study."""
import json
from pathlib import Path

from ..evaluation.holdout import check_inputs, check_signed
from ..models.artifacts import _verified_bytes
from ..models.inference import InferenceService
from ..models.previous_leg import PreviousLegService

DATA = Path("data/processed")
ARCHIVE = Path("artifacts/holdout-2023")
OFFICIAL = Path("reports/holdout-2023")
DIRECTORIES = {"features": DATA / "set-a-v1", "labels": DATA / "set-a-v2-labels",
               "weather": DATA / "set-b-v1-lag0", "set_c": DATA / "set-c-v2", "set_d": DATA / "set-d-v1"}


def verify():
    for name in ("results.json", "slices.csv"):
        if (ARCHIVE / name).read_bytes() != (OFFICIAL / name).read_bytes():
            raise ValueError(f"Archive differs from committed {name}")
    result = json.loads((OFFICIAL / "results.json").read_text())
    if result["run"] != "holdout_2023" or not result["holdout_used"] or result["split"] != "test":
        raise ValueError("Expected the official 2023 archive.")
    labels = json.loads((DIRECTORIES["labels"] / "manifest.json").read_text())
    for relative, expected in labels["file_sha256"].items():
        name, subpath = relative.split("/", 1)
        _verified_bytes(DIRECTORIES[name] / subpath, expected)
    bundles = {}
    for key in "ABCD":
        version = "v1" if key in "AB" else "v2"
        path = Path(f"artifacts/frozen-{version}-set-{key.lower()}/freeze_manifest.json")
        signed = Path("frozen") / ("freeze_manifest.json" if key == "C" else f"freeze_manifest_set_{key.lower()}.json")
        pin = result["manifests"][key]
        _verified_bytes(path, pin["sha256"])
        manifest = check_signed(path, signed, False)
        if manifest["feature_set"] != key or manifest["code"]["git_commit"] != pin["git_commit"]:
            raise ValueError(f"Wrong archive provenance for Set {key}")
        for rehearsal, suffix in ((True, ""), (False, "-all")):
            check_inputs(manifest, DIRECTORIES["labels"], DIRECTORIES["weather"],
                         DATA / ("set-c-v2" + suffix), rehearsal, DATA / ("set-d-v1" + suffix))
        for model in manifest["tasks"].values():
            _verified_bytes(path.parent / model["model_file"], model["model_sha256"])
        bundles[key] = {"manifest": str(path.resolve()), "sha256": pin["sha256"]}
    return bundles


def services(bundles, *, include_b=True):
    def load(key, fallback=None):
        spec = bundles[key]
        return InferenceService(spec["manifest"], trusted_manifest_sha256=spec["sha256"], fallback=fallback)

    a = load("A")
    c = load("C", a)
    d = PreviousLegService(c, Path(bundles["D"]["manifest"]), trusted_manifest_sha256=bundles["D"]["sha256"])
    loaded = {"A": a}
    if include_b:
        loaded["B"] = load("B", a)
    return {**loaded, "C": c, "D": d}
