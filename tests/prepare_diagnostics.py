"""Build a NEW synthetic validation archive for reporting tests. No real inputs."""

import argparse
from pathlib import Path

from flight_delay_prediction.data.set_c import build_set_c
from flight_delay_prediction.evaluation.compare import compare_runs
from flight_delay_prediction.models.freeze import freeze_experiment
from flight_delay_prediction.models.train_baselines import run_baselines
from flight_delay_prediction.models.train_boosted import run_boosted
from models.synthetic import build_dataset


def prepare(root):
    root.mkdir(parents=True, exist_ok=False)
    (root / "SYNTHETIC").write_text("Synthetic flights only. Not study results.\n")
    months = [("2021-12", 1200, 1), ("2022-02", 200, 2000)]
    months.extend((f"2022-{m:02d}", 160, m * 1000) for m in range(7, 13))
    features, labels, weather = build_dataset(root, months, with_weather=True, destinations=("BOS", "LAX"))
    context = root / "set-c"
    build_set_c(features, labels, context)
    run_baselines(features, labels, root / "baselines")
    previous = None
    for name, options in (("A", {}), ("B", {"weather": weather}), ("C", {"weather": weather, "set_c": context})):
        run = root / f"raw-{name}"
        run_boosted(features, labels, run, trials=1, tune_rows=600, **options)
        freeze_experiment([run], features, labels, root / f"selected-{name}", allow_dirty=True, **options)
        if previous:
            compare_runs(previous, run, root / f"compare-{name}")
        previous = run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    prepare(parser.parse_args().output)
