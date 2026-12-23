"""Measure trusted replay model loading, warm prediction and local TreeSHAP."""

import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from flight_delay_prediction.__main__ import DEFAULT_CONFIG
from flight_delay_prediction.data.replay import ReplayStore
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.models.explain import explain_flight
from flight_delay_prediction.models.inference import InferenceService


def load(config_path):
    config = json.loads(config_path.read_text())
    root = config_path.parent

    def bundle(spec, fallback=None):
        return InferenceService(root / spec["manifest"], trusted_manifest_sha256=spec["sha256"],
                                families=spec.get("families"), fallback=fallback)

    fallback = bundle(config["fallback"]) if config.get("fallback") else None
    return config, bundle(config["primary"], fallback)


def measure(call, count):
    durations = []
    for _ in range(count):
        start = perf_counter()
        call()
        durations.append((perf_counter() - start) * 1000)
    return {"n": count, "median_ms": float(np.median(durations)),
            "min_ms": min(durations), "max_ms": max(durations)}


def benchmark(args):
    cold = []
    for _ in range(args.cold):
        result = subprocess.run([sys.executable, __file__, "--config", str(args.config), "--cold-child"],
                                check=True, capture_output=True, text=True)
        cold.append(float(result.stdout.strip()))
    config, service = load(args.config)
    root = args.config.parent
    store = ReplayStore(load_study_config(DEFAULT_CONFIG), root / config["features"], **{
        name: root / config[name] for name in ("weather", "set_c") if config.get(name)})
    report = {
        "environment": {"platform": platform.platform(), "python": platform.python_version(),
                        **{pkg: version(pkg) for pkg in ("streamlit", "pyarrow", "lightgbm", "catboost",
                                                         "xgboost", "numpy", "pandas")}},
        "config": str(args.config), "synthetic": config.get("synthetic", False),
        "cold_load": {"n": len(cold), "median_ms": float(np.median(cold)),
                      "min_ms": min(cold), "max_ms": max(cold)},
        "cases": [],
    }
    for key in config["examples"]:
        row, wx, context = store.inputs(key, service.feature_set)
        kwargs = {"weather": wx, "context": context}
        prediction = service.predict(row, **kwargs)
        entry = {"flight_id": key, "feature_path": prediction.feature_path,
                 "warm_prediction": measure(lambda: service.predict(row, **kwargs), args.predictions),
                 "explanations": {}}
        for task in service.models:
            explain_flight(service, task, row, **kwargs)
            entry["explanations"][task] = measure(lambda: explain_flight(service, task, row, **kwargs),
                                                  args.explanations)
        report["cases"].append(entry)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--cold", type=int, default=5)
    parser.add_argument("--predictions", type=int, default=20)
    parser.add_argument("--explanations", type=int, default=10)
    parser.add_argument("--cold-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.cold, args.predictions, args.explanations) < 1:
        parser.error("Measurement counts must be positive.")
    if args.cold_child:
        start = perf_counter()
        load(args.config)
        print((perf_counter() - start) * 1000)
    else:
        print(json.dumps(benchmark(args), indent=2))


if __name__ == "__main__":
    main()
