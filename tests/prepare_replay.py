"""Create a disposable, synthetic replay bundle outside the Streamlit process."""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.train_boosted import run_boosted
from models.synthetic import build_dataset


def prepare(root: Path):
    root.mkdir(parents=True, exist_ok=False)
    months = (("2021-12", 900, 1), ("2022-02", 200, 1000),
              ("2022-08", 500, 2000), ("2022-11", 300, 3000))
    features, labels, weather = build_dataset(root, months, with_weather=True, destinations=("LAX", "BOS"), origins=("JFK",))
    config = {"synthetic": True, "features": features.name, "labels": labels.name, "weather": weather.name}
    for role, panel in (("fallback", None), ("primary", weather)):
        run, bundle = root / f"training-{role}", root / role
        run_boosted(features, labels, run, trials=1, tune_rows=500, families=("lightgbm",), weather=panel)
        freeze_experiment([run], features, labels, bundle, weather=panel, allow_dirty=True)
        path = bundle / "freeze_manifest.json"
        config[role] = {"manifest": str(path.relative_to(root)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    # Pick examples only after fitting. Case names stay out of the model inputs.
    partition = Path("split=validation") / f"service_month={months[-1][0]}"
    def rows(directory, filename):
        return {r["flight_id"]: r for r in pq.ParquetFile(directory / partition / filename).read().to_pylist()}

    outcomes = rows(labels, "labels.parquet")
    observations = rows(weather, "weather.parquet")
    cases = {}
    for key, flight in rows(features, "features.parquet").items():
        if flight["origin"] == flight["destination"]:
            continue
        label = outcomes[key]
        if observations[key]["destination_wx_missing"]:
            case = "missing weather"
        elif label["cancelled"]:
            case = "canceled"
        elif label["delay_15_target"]:
            case = "delayed"
        else:
            case = "ordinary"
        cases.setdefault(case, key)
    config["examples"] = [cases[k] for k in ("ordinary", "delayed", "canceled", "missing weather")]
    (root / "replay.json").write_text(json.dumps(config, indent=2) + "\n")
    for name, key in cases.items():
        print(f"{name}: {key}")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args().output)
