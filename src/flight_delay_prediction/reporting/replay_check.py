"""Verify frozen development replay, validation parity, timings and optional AppTest."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from ..__main__ import DEFAULT_CONFIG
from ..data.replay import ReplayStore
from ..data.study import load_study_config
from ..models.explain import explain_flight
from .frozen import DIRECTORIES, services, verify


def examples():
    def month(key, filename):
        path = DIRECTORIES[key] / "split=validation/service_month=2022-07" / filename
        return pd.read_parquet(path).set_index("flight_id")

    labels = month("labels", "labels.parquet")
    weather = month("weather", "weather.parquet")
    linked = month("set_d", "set_d.parquet").prior_link.eq(1)
    missing = weather.filter(regex="_wx_missing$").any(axis=1)
    stale = weather.filter(regex="_wx_stale$").any(axis=1)
    ordinary = labels.delay_eligible.eq(1) & labels.departure_delay_minutes.between(0, 14)
    eligible = ~missing & ~stale & labels.delay_eligible.eq(1)
    masks = {"ordinary": ordinary & eligible & linked,
             "severe": (labels.departure_delay_minutes >= 60) & eligible & linked,
             "canceled": labels.cancelled.eq(1) & ~missing,
             "unlinked": ~linked & eligible, "missing": missing, "stale": stale & ~missing & linked & labels.delay_eligible.eq(1)}
    return {case: mask[mask].index[0] for case, mask in masks.items()}


def values(result):
    return dict(cancellation=result.cancellation_probability, delay_15=result.delay_15_probability_if_operated,
                delay_minutes=result.delay_minutes_if_operated)


def parity(bundles, models, store, cases):
    errors = {}
    for key, service in models.items():
        root = Path(bundles[key]["manifest"]).parent
        for task, model in service.models.items():
            scores = pd.read_parquet(root / f"scores_2022_{task}.parquet",
                                     filters=[("flight_id", "in", list(cases.values()))]).set_index("flight_id")
            column = "calibrated" if model.calibrator else "raw"
            differences = []
            for case, flight in cases.items():
                if flight not in scores.index or (case == "missing" and key != "A"):
                    continue
                row, wx, context = store.inputs(flight, "C" if key == "D" else key)
                options = {"prior": store.prior_leg(flight)} if key == "D" else {}
                result = service.predict(row, weather=wx, context=context, **options)
                actual = values(result)[task]
                expected = scores.at[flight, column]
                if not np.isclose(actual, expected, rtol=1e-7, atol=1e-7):
                    raise ValueError((case, key, task, actual, expected))
                if model.threshold is not None:
                    assert int(actual >= model.threshold) == scores.at[flight, "decision"]
                differences.append(abs(actual - expected))
            errors[f"{key}_{task}"] = [len(differences), float(max(differences))]
    return errors


def all_validation(bundles, models):
    """Check every archived development row with its original batch model and weather policy."""
    from ..data.fixture import SET_A_COLUMNS
    from ..data.dataset import load_split, attach_weather, attach_set_c, attach_set_d, linked_only
    from ..models.train_boosted import _inputs
    from ..models.baselines import TASKS

    checks = {}
    table = load_split(DIRECTORIES["features"], DIRECTORIES["labels"], "validation")
    for key, service in models.items():
        if key != "A":
            directory = {"B": "weather", "C": "set_c", "D": "set_d"}[key]
            attach = {"B": attach_weather, "C": attach_set_c, "D": attach_set_d}[key]
            table, _ = attach(table, DIRECTORIES[directory], "validation")
        if key == "D":
            table = linked_only(table)
        for task, model in service.models.items():
            spec = TASKS[task]
            extra = list(model.encoder.extra_columns)
            frame = table.select(["flight_id", spec["eligible"], *SET_A_COLUMNS, *extra]).to_pandas()
            frame = frame.loc[frame[spec["eligible"]].eq(1)]
            root = Path(bundles[key]["manifest"]).parent
            scores = pd.read_parquet(root / f"scores_2022_{task}.parquet").set_index("flight_id")
            if not scores.index.is_unique or len(scores) != len(frame) or not frame.flight_id.is_unique:
                raise ValueError("Invalid validation membership")
            saved = scores.loc[frame.flight_id]
            column = "calibrated" if model.calibrator else "raw"
            maximum = 0.
            for start in range(0, len(frame), 50000):
                chunk = slice(start, start + 50000)
                actual = model.predict(_inputs(frame.iloc[chunk], extra))
                expected = saved.iloc[chunk]
                np.testing.assert_allclose(actual, expected[column], atol=1e-7, rtol=1e-7)
                maximum = max(maximum, float(np.abs(actual - expected[column]).max()))
                if model.threshold is not None:
                    np.testing.assert_array_equal(actual >= model.threshold, expected.decision)
            checks[f"{key}_{task}"] = [len(frame), maximum]
            print(key, task, len(frame), maximum, flush=True)
    return checks


def run(output, ui, full=False):
    output.mkdir(parents=True, exist_ok=False)
    bundles = verify()
    start = perf_counter()
    models = services(bundles, include_b=False)
    report = {"load_acd_ms": 1000 * (perf_counter() - start)}
    from ..models.inference import InferenceService

    spec = bundles["B"]
    models["B"] = InferenceService(spec["manifest"], trusted_manifest_sha256=spec["sha256"], fallback=models["A"])
    models = {key: models[key] for key in "ABCD"}
    cases = examples()
    config = {name: str(path.resolve()) for name, path in DIRECTORIES.items()}
    config.update(primary=bundles["C"], delay=bundles["D"], fallback=bundles["A"], examples=list(cases.values()))
    path = output / "replay.json"
    path.write_text(json.dumps(config, indent=2))
    store = ReplayStore(load_study_config(DEFAULT_CONFIG), **DIRECTORIES)
    report["validation_count_max_error"] = parity(bundles, models, store, cases)
    if full:
        report["full_validation"] = all_validation(bundles, models)
    service = models["D"]
    if ui:
        from streamlit.testing.v1 import AppTest

        os.environ["FLIGHT_REPLAY_CONFIG"] = str(path.resolve())
        start = perf_counter()
        app = AppTest.from_file(str(Path("app/streamlit_app.py").resolve()), default_timeout=90).run()
        report["first_apptest_ms"] = 1000 * (perf_counter() - start)
    timings = {"lookup": [], "prediction": [], "explanation": []}
    report["cases"] = {}
    # Prime inference and each task's explanation outside the timed samples.
    key = next(iter(cases.values()))
    row, wx, context = store.inputs(key, "C")
    options = dict(weather=wx, context=context, prior=store.prior_leg(key))
    for task in values(service.predict(row, **options)):
        explain_flight(service, task, row, **options)
    for index, (case, flight) in enumerate(cases.items()):
        for _ in range(3):
            start = perf_counter()
            row, wx, context = store.inputs(flight, "C")
            prior = store.prior_leg(flight)
            timings["lookup"].append(1000 * (perf_counter() - start))
            options = dict(weather=wx, context=context, prior=prior)
            start = perf_counter()
            result = service.predict(row, **options)
            timings["prediction"].append(1000 * (perf_counter() - start))
        record = dict(flight=flight, paths=result.task_paths, scores=values(result), shap={})
        for task, score in values(result).items():
            start = perf_counter()
            e = explain_flight(service, task, row, **options)
            timings["explanation"].append(1000 * (perf_counter() - start))
            assert e.model_version == result.task_versions[task] and np.isclose(e.prediction[0], score)
            record["shap"][task] = e.feature_set
        if ui:
            app.selectbox[0].select_index(index).run()
            assert not app.error and not app.exception, (app.error, app.exception)
            assert bool(app.warning) == (case in ("missing", "stale"))
            assert not any("Recorded outcome" in item.value for item in app.info)
            record["ui"] = [m.value for m in app.metric]
            assert record["ui"] == [f"{result.cancellation_probability:.1%}",
                                    f"{result.delay_15_probability_if_operated:.1%}",
                                    f"{result.delay_minutes_if_operated:.1f} min"]
            assert all(any(version[:12] in c.value for c in app.caption) for version in result.task_versions.values())
            app.checkbox[0].set_value(True).run()
            for i, task in enumerate(values(result)):
                app.selectbox(key="explanation_task").select_index(i).run()
                assert any(result.task_versions[task] in c.value for c in app.caption), app.info
            app.checkbox[0].set_value(False).run()
        report["cases"][case] = record
        print(case, record, flush=True)
    if ui:
        app.radio[0].set_value("Flight ID").run()
        app.text_input[0].set_value("invalid").run()
        assert app.error and not app.metric and not app.exception
        report["invalid"] = app.error[0].value
    report["median_ms"] = {k: median(v) for k, v in timings.items()}
    report["samples_ms"] = timings
    (output / "verification.json").write_text(json.dumps(report, indent=2))
    print(report["median_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ui", action="store_true")
    parser.add_argument("--full-validation", action="store_true")
    args = parser.parse_args()
    run(args.output, args.ui, args.full_validation)
