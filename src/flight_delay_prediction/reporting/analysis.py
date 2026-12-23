"""Matched validation comparisons, diagnostic slices and fixed-configuration refits."""

import json

import numpy as np
import pandas as pd

from ..data.dataset import attach_set_c, attach_weather, load_split
from ..evaluation.compare import TASKS as METRICS
from ..evaluation.holdout import LOW_SAMPLE
from ..evaluation.metrics import classification_metrics, regression_metrics
from ..models.baselines import TASKS
from ..models.boosted import BoostedEncoder, make_model, predict
from ..models.train_boosted import _inputs
from .archives import BASELINES, digest, match, validation_rows


def metrics(task, y, scores, threshold=None):
    if TASKS[task]["kind"] == "classification":
        return classification_metrics(y, scores, threshold)
    return regression_metrics(y, scores)


def group_metrics(task, frame, scores, airports, weather):
    month = frame.service_date.dt.month
    origin = frame.index.str.split("|", regex=False).str[3]
    if airports is None:
        airports = sorted(set(origin))
    groups = {
        "Airport": (np.where(origin.isin(airports), origin, "OTHER"), [*airports, "OTHER"]),
        "Season": (month.map(lambda m: ("DJF", "MAM", "JJA", "SON")[(m % 12) // 3]), ["JJA", "SON", "DJF"]),
        "Month": (month, range(7, 13)),
        "Weather": (None, ["Available", "Missing"]),
    }
    if weather is not None:
        flags = weather.reindex(frame.index)
        if flags.isna().any():
            raise ValueError("Missing weather metadata for eligible flight IDs.")
        groups["Weather"] = (np.where(flags, "Missing", "Available"), groups["Weather"][1])
    result = []
    for dimension, (values, levels) in groups.items():
        for level in levels:
            mask = np.zeros(len(scores), bool) if values is None else np.asarray(values == level)
            stats = metrics(task, frame.y_true[mask], scores[mask])
            label = f"2022-{level:02d}" if dimension == "Month" else str(level)
            result.append(dict(group=dimension, label=label, metadata_available=values is not None,
                               low_sample=stats.get("positive_count", stats["eligible_count"]) < LOW_SAMPLE,
                               **stats))
    return result


def comparisons(task, reference, runs, family):
    """Separate raw-family scores from selected policies. Never inner-join cohorts."""
    raw, selected, baselines = {}, {}, {}
    for run in runs:
        if task not in run.meta["tasks"]:
            continue
        table = reference if run is runs[0] else run.read(task)
        match(reference, table)
        spec = run.meta["tasks"][task]
        if run.baseline:
            for col in BASELINES[TASKS[task]["kind"]]:
                baselines[col] = metrics(task, table.y_true, table[col])
        elif run.frozen:
            policy = run.selection(task, family)
            selected[run.feature] = {**policy, **metrics(task, table.y_true, table[policy["column"]],
                                                      policy["threshold"])}
        else:
            for col in spec["families"]:
                raw.setdefault(run.feature, {})[col] = metrics(task, table.y_true, table[col])
    return {"raw": raw, "selected": selected, "baselines": baselines}


def intervals(task, reference, comparison, runs, archives):
    """Carry forward only original, verified, same-family paired day intervals."""
    result = []
    ids = {r.feature: r.root.name for r in runs if not r.frozen and not r.baseline}
    key, unit = METRICS[task]
    for data in archives:
        left, right = data["feature_set_a"], data["feature_set_b"]
        if left == right or ids.get(left) != data["run_a"] or ids.get(right) != data["run_b"]:
            raise ValueError("Bootstrap run IDs must match the supplied raw archives.")
        for row in data["rows"]:
            if row["task"] != task or row["window"] != "aside_2022_jul_dec":
                continue
            family = row["family"]
            a, b = (comparison["raw"][s][family][key] for s in (left, right))
            if a is None or b is None:
                continue
            if (row["metric"] != unit or row["flights"] != len(reference)
                    or row["days"] != reference.service_date.nunique()
                    or not np.allclose([row["a"], row["b"], row["difference"]], [a, b, b - a],
                                       atol=1e-10, rtol=1e-9)):
                raise ValueError("Archived interval does not match validation metrics or cohort.")
            if "ci_low" in row:
                if not np.isfinite([row["ci_low"], row["ci_high"]]).all() or row["ci_low"] > row["ci_high"]:
                    raise ValueError("Invalid bootstrap interval.")
                result.append(dict(pair=f"{right} − {left}", seed=data["seed"], **row))
    return result


def learning_data(run, args):
    if not args.features or not args.labels or digest(args.labels / "manifest.json") != run.dataset:
        raise ValueError("Learning curves require --features and matching --labels.")
    if run.feature in ("B", "C") and not args.weather:
        raise ValueError("Learning curves require --weather for Set B/C.")
    if run.feature == "C":
        if not args.set_c or json.loads((args.set_c / "set_c_report.json").read_text())["holdout_included"]:
            raise ValueError("Supply a development-only --set-c directory.")
    frames = []
    for split in ("train", "validation"):
        table = load_split(args.features, args.labels, split)
        names = []
        if run.feature in ("B", "C"):
            table, names = attach_weather(table, args.weather, split)
        if run.feature == "C":
            table, context = attach_set_c(table, args.set_c, split)
            names += context
        if "allowlist" in run.meta and names != run.meta["allowlist"]["added_numeric"]:
            raise ValueError("Learning inputs differ from the selected feature order.")
        frame = table.to_pandas()
        dates = pd.to_datetime(frame.service_date)
        if split == "train" and not dates.dt.year.between(2019, 2021).all():
            raise ValueError("Training subsets must contain only 2019–2021 flights.")
        if not frame.flight_id.is_unique:
            raise ValueError("Duplicate learning-curve IDs.")
        frames.append(frame)
    return *frames, names


def learning_curve(task, reference, policy, data, seed, fractions):
    train, validation, extra = data
    spec = TASKS[task]
    fit = train.loc[train[spec["eligible"]]]
    score = validation.loc[validation[spec["eligible"]]].copy()
    score["y_true"] = score[spec["target"]]
    score = validation_rows(score, task)
    match(reference, score)
    order = np.random.default_rng(seed).permutation(len(fit))
    family = policy["family"]
    x_score = _inputs(score, extra)
    points = []
    for size in sorted({max(1, int(len(fit) * f)) for f in fractions}):
        subset = fit.iloc[np.sort(order[:size])]
        y = subset[spec["target"]].to_numpy()
        if spec["kind"] == "classification" and np.unique(y).size < 2:
            points.append({"size": size, "score": None, "reason": "single training class"})
            continue
        x = _inputs(subset, extra)
        encoder = BoostedEncoder(tuple(extra)).fit(x)
        model = make_model(family, spec["kind"], policy["params"], seed, policy["objective"])
        model.fit(encoder.transform(x, family), y)
        values = predict(model, spec["kind"], encoder.transform(x_score, family))
        points.append({"size": size, "score": metrics(task, score.y_true, values)[METRICS[task][0]]})
    return points
