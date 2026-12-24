"""Reproduce Set C and linked Set D learning curves on development data."""
import argparse
import json
import math
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
from matplotlib.backends.backend_pdf import PdfPages

from ..data.dataset import attach_set_c, attach_set_d, attach_weather, linked_only, load_split
from ..data.fixture import SET_A_COLUMNS
from ..evaluation.compare import TASKS as METRICS, _metric
from ..evaluation.holdout import check_inputs, check_signed
from ..models.baselines import TASKS
from ..models.boosted import BoostedEncoder, make_model, predict
from ..models.train_boosted import _inputs
from .archives import Archive, END, START, digest, match, validation_rows

PERCENTAGES = (10, 25, 50)
TASK_NAMES = {"cancellation": "Cancellation", "delay_15": "Delay ≥15 min if operated",
              "delay_minutes": "Delay minutes if operated"}


def _write_json(path, document):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _source(root):
    paths = {name: root / "data" / "processed" / directory for name, directory in (
        ("features", "set-a-v1"), ("labels", "set-a-v2-labels"), ("weather", "set-b-v1-lag0"),
        ("set_c", "set-c-v2"), ("set_d", "set-d-v1"),
    )}
    reports = {"labels": "manifest.json", "weather": "weather_report.json",
               "set_c": "set_c_report.json", "set_d": "set_d_report.json"}
    report_paths = {name: paths[name] / file for name, file in reports.items()}
    for name in ("set_c", "set_d"):
        if json.loads(report_paths[name].read_text())["holdout_included"] is not False:
            raise ValueError(f"Use the development-only {name} build.")
    for name, folder in paths.items():
        for split, first, last in (("train", "2019-01", "2021-12"), ("validation", "2022-01", "2022-12")):
            for partition in (folder / f"split={split}").glob("service_month=*"):
                if not first <= partition.name.split("=")[1] <= last:
                    raise ValueError(f"Unexpected partition in {name}: {partition.name}")
    for relative, expected in json.loads(report_paths["labels"].read_text())["file_sha256"].items():
        name, subpath = relative.split("/", 1)
        if subpath.split("/", 1)[0] in ("split=train", "split=validation"):
            if digest(paths[name] / subpath) != expected:
                raise ValueError(f"Development source checksum mismatch: {relative}")
    # Hash development partitions only. The freeze does not pin each C and D partition.
    sources = {str(path.relative_to(root)): digest(path) for path in report_paths.values()}
    for folder in paths.values():
        for split in ("train", "validation"):
            for path in sorted((folder / f"split={split}").glob("service_month=*/*.parquet")):
                key = str(path.relative_to(root))
                if key not in sources:
                    sources[key] = digest(path)
    return paths, sources


def _tables(paths, feature_set, manifest):
    tables = []
    for split, first, last in (("train", "2019-01-01", "2021-12-31"), ("validation", START, END)):
        table = load_split(paths["features"], paths["labels"], split)
        table, weather = attach_weather(table, paths["weather"], split)
        table, context = attach_set_c(table, paths["set_c"], split)
        extra = weather + context
        if feature_set == "D":
            table, prior = attach_set_d(table, paths["set_d"], split)
            table = linked_only(table)
            extra += prior
        if extra != manifest["allowlist"]["added_numeric"]:
            raise ValueError(f"Set {feature_set}: feature order differs from the freeze.")
        date = pc.utf8_slice_codeunits(table["flight_id"], 0, 10)
        in_window = pc.and_(pc.greater_equal(date, first), pc.less_equal(date, last))
        if split == "validation":
            table = table.filter(in_window)
        elif not pc.all(in_window).as_py():
            raise ValueError("Training IDs must be dated 2019–2021.")
        if pc.count_distinct(table["flight_id"]).as_py() != table.num_rows:
            raise ValueError("Duplicate or missing flight IDs.")
        tables.append(table)
    return *tables, extra


def _score_fit(train, indices, validation_inputs, truth, extra, task, meta, threads):
    spec = TASKS[task]
    subset = train.take(indices).select([*SET_A_COLUMNS, *extra, spec["target"]]).to_pandas()
    x = _inputs(subset, extra)
    y = subset[spec["target"]].to_numpy()
    encoder = BoostedEncoder(tuple(extra)).fit(x)
    family = meta["family"]
    model = make_model(family, spec["kind"], meta["params"], meta["seed"], meta["objective"])
    model.set_params(**({"thread_count": threads} if family == "catboost" else {"n_jobs": threads}))
    model.fit(encoder.transform(x, family), y)
    trained = monotonic()
    values = predict(model, spec["kind"], encoder.transform(validation_inputs, family))
    if not np.isfinite(values).all():
        raise ValueError("Diagnostic predictions contain nonfinite values.")
    score = _metric(METRICS[task][1], truth, values)
    return score, trained


def _curve(output, archive, feature_set, task, train, validation, extra, threads, inputs):
    spec = TASKS[task]
    entry = archive.meta["tasks"][task]
    reference = archive.read(task)
    train = train.filter(train[spec["eligible"]])
    if train.num_rows != entry["train_rows"]:
        raise ValueError(f"{feature_set} {task}: training count differs from the freeze.")
    eligible = validation.filter(validation[spec["eligible"]])
    frame = eligible.select(
        ["flight_id", "service_date", *SET_A_COLUMNS, *extra, spec["target"]]
    ).to_pandas().rename(columns={spec["target"]: "y_true"})
    validation_rows_sorted = validation_rows(frame, task)
    match(reference, validation_rows_sorted)
    truth = reference.y_true.to_numpy()
    x_score = _inputs(validation_rows_sorted, extra)
    metric, label = METRICS[task]
    policy = archive.selection(task, None)
    seed = archive.meta["seed"]
    metadata = {
        "feature_set": feature_set, "task": task, "metric": metric, "seed": seed,
        "thread_count": threads, "family": policy["family"], "params": policy["params"],
        "objective": policy["objective"], "selected_run": policy["run"],
        "official_score_column": policy["column"], "comparison_column": "raw",
        "train_rows": train.num_rows, "validation_rows": len(reference),
        "validation_start": START, "validation_end": END, "model_inputs": extra,
        "source": {**archive.source, "files": dict(archive.source["files"])},
        "input_manifest_sha256": inputs,
    }
    full_score = _metric(label, truth, reference.raw.to_numpy())
    points = [{"percent": 100, "rows": train.num_rows, "score": full_score, "source": "archived_validation"}]
    order = np.random.default_rng(seed).permutation(train.num_rows)
    for percent in PERCENTAGES:
        size = train.num_rows * percent // 100
        path = output / f"{feature_set}_{task}_{percent}.json"
        expected = {"percent": percent, "rows": size, "source": "diagnostic_fit"}
        if path.is_file():
            record = json.loads(path.read_text())
            point = record["point"]
            if (record["series"] != metadata or any(point.get(k) != v for k, v in expected.items())
                    or not math.isfinite(point["score"]) or point["score"] < 0
                    or (label == "AP" and point["score"] > 1)
                    or not math.isfinite(point["seconds"]) or point["seconds"] <= 0):
                raise ValueError(f"Checkpoint does not match this run: {path}")
            print(f"Reusing {path.name}", flush=True)
        else:
            print(f"Fitting Set {feature_set} {task} at {percent}% ({size:,} rows)", flush=True)
            start = monotonic()
            score, trained = _score_fit(train, np.sort(order[:size]), x_score, truth, extra, task, metadata, threads)
            point = {**expected, "score": score, "seconds": monotonic() - start, "fit_seconds": trained - start}
            _write_json(path, {"series": metadata, "point": point})
            print(f"Completed {path.name}: {score:.8f} ({point['seconds']:.1f}s)", flush=True)
        points.append(point)
    return {**metadata, "points": sorted(points, key=lambda point: point["percent"])}


def _figures(output, series):
    with PdfPages(output / "learning_curves.pdf") as pdf:
        for item in series:
            fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
            points = item["points"]
            x, y = [p["rows"] for p in points], [p["score"] for p in points]
            ax.plot(x, y, color="#1e6091", marker="o", linewidth=1.6)
            ax.scatter(x[-1], y[-1], s=85, facecolor="white", edgecolor="#1e6091", linewidth=2, zorder=3)
            task = item["task"]
            metric = "Average precision" if task != "delay_minutes" else "MAE (minutes)"
            ax.set(title=f"Set {item['feature_set']} · {TASK_NAMES[task]}",
                   xlabel="Eligible training flights (2019–2021)", ylabel=metric)
            ax.set_xticks(x, [f"{p['rows']:,}\n{p['percent']}%" for p in points])
            ax.grid(axis="y", alpha=.22)
            caption = f"Jul–Dec 2022 validation · {item['validation_rows']:,} flights · {item['family']}"
            ax.text(0, -.25, f"{caption}\nOpen marker: archived 100% point", transform=ax.transAxes, fontsize=9)
            fig.savefig(output / f"learning_{item['feature_set']}_{task}.png", dpi=240)
            pdf.savefig(fig)
            plt.close(fig)


def _feature_curves(source_root, output, paths, threads, plan, feature_set):
    key = feature_set.lower()
    path = source_root / "artifacts" / f"frozen-v2-set-{key}" / "freeze_manifest.json"
    signed = Path("frozen") / ("freeze_manifest.json" if feature_set == "C" else "freeze_manifest_set_d.json")
    manifest = check_signed(path, signed, False)
    check_inputs(manifest, paths["labels"], paths["weather"], paths["set_c"], True, paths["set_d"])
    archive = Archive(path, allow_set_d=True)
    if archive.feature != feature_set or not archive.frozen:
        raise ValueError(f"Expected the signed Set {feature_set} archive.")
    train, validation, extra = _tables(paths, feature_set, manifest)
    return [
        _curve(output, archive, feature_set, task, train, validation, extra, threads, digest(plan))
        for task in TASKS if task in manifest["tasks"]
    ]


def run(source_root, output, threads, resume):
    base = Path("artifacts/development-17").resolve()
    if output.is_symlink() or output.resolve().parent != base:
        raise ValueError("Use a run directory directly under artifacts/development-17.")
    if output.exists() != resume:
        raise ValueError("Use a new directory for a fresh run, or --resume for an existing run.")
    paths, sources = _source(source_root)
    protocol = {
        "input_sha256": sources, "percentages": list(PERCENTAGES), "threads": threads,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("catboost", "lightgbm", "numpy", "pandas", "pyarrow", "scikit-learn")},
        "sampling": "Seeded permutation of eligible rows sorted by flight ID. Nested prefixes.",
        "scores": "Uncalibrated probabilities for AP; nonnegative clipped regression predictions for MAE.",
        "holdout_used": False,
    }
    plan = output / "inputs.json"
    if resume:
        if json.loads(plan.read_text()) != protocol:
            raise ValueError("The existing run uses different inputs or runtime.")
    else:
        output.mkdir(parents=True)
        _write_json(plan, protocol)
    series = []
    for feature_set in ("C", "D"):
        series.extend(_feature_curves(source_root, output, paths, threads, plan, feature_set))
    _figures(output, series)
    figure_paths = [*sorted(output.glob("learning_*.png")), output / "learning_curves.pdf"]
    figures = {p.name: digest(p) for p in figure_paths}
    _write_json(output / "learning_curves.json", {"protocol": protocol, "series": series, "figures": figures})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Checkout with the frozen local package")
    parser.add_argument("--output", type=Path, required=True, help="Run directory under artifacts/development-17")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.source_root.resolve(), args.output, args.threads, args.resume)


if __name__ == "__main__":
    main()
