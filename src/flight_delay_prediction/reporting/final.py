"""Audit the archived predictions and render the final panels. No model scoring."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from ..evaluation.holdout import _slices, _at_threshold, calibration_error, _brier_choice, _claims, LOW_SAMPLE
from ..evaluation.metrics import classification_metrics, regression_metrics
from ..models.baselines import TASKS
from . import figures as plots
from .archives import digest
from .frozen import ARCHIVE, OFFICIAL, DIRECTORIES, verify

LABELS = {"A": "A · schedule", "B": "B · weather", "C": "C v2 · operations", "D": "D linked / C otherwise"}


def compare(actual, expected, name):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value, f"{name}/{key}")
    elif isinstance(expected, (int, float)):
        if actual is None or not np.isclose(actual, expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{name}: {actual} differs from {expected}")
    elif actual != expected:
        raise ValueError(f"{name}: {actual} differs from {expected}")


def partitions(directory, filename, columns):
    paths = sorted(directory.glob("split=test/service_month=2023-0[1-8]/" + filename))
    if len(paths) != 8:
        raise ValueError(f"Incomplete holdout partitions in {directory}")
    return pd.concat(pd.read_parquet(p, columns=["flight_id", *columns]) for p in paths).set_index("flight_id")


def cohort(definition):
    data = partitions(DIRECTORIES["features"], "features.parquet", ["origin", "scheduled_departure_hhmm"])
    for key, name, cols in [
        ("weather", "weather", definition["missing_weather"]["columns"]),
        ("labels", "labels", [field for t in TASKS.values() for field in (t["eligible"], t["target"])]),
        ("set_d", "set_d", ["prior_link"]),
    ]:
        directory = DIRECTORIES[key]
        if key == "set_d":
            directory = directory.with_name(directory.name + "-all")
        other = partitions(directory, name + ".parquet", list(dict.fromkeys(cols)))
        if not data.index.is_unique or not data.index.sort_values().equals(other.index.sort_values()):
            raise ValueError(f"Unmatched IDs in {key}")
        data = data.join(other, validate="one_to_one")
    if not data.prior_link.isin([0, 1]).all():
        raise ValueError("Invalid leg indicators")
    return data


def read_task(task, entry, data):
    frame = pd.read_parquet(ARCHIVE / f"predictions_{task}.parquet").set_index("flight_id")
    labels = data.loc[data[TASKS[task]["eligible"]].astype(bool), TASKS[task]["target"]]
    dates = pd.to_datetime(frame.service_date)
    if (len(frame) != entry["eligible"] or not frame.index.is_unique
            or not dates.between("2023-01-01", "2023-08-31").all()
            or not (dates.dt.strftime("%Y-%m-%d") == frame.index.str[:10]).all()
            or not labels.index.sort_values().equals(frame.index.sort_values())
            or not np.array_equal(labels.loc[frame.index].to_numpy(float), frame.y_true)):
        raise ValueError(f"Incorrect {task} archive cohort")
    return frame


def audit(task, entry, frame, data, manifests):
    linked = data.prior_link.eq(1).to_numpy()
    y = frame.y_true.to_numpy()
    binary = task != "delay_minutes"
    metrics = {}
    for key, official in entry["methods"].items():
        scores = frame[key].to_numpy()
        if not np.isfinite(scores).all() or min(scores) < 0 or (binary and max(scores) > 1):
            raise ValueError(f"Invalid {task} archive scores for {key}")
        if key == "D" and not np.array_equal(scores[~linked], frame.C.to_numpy()[~linked]):
            raise ValueError("Unlinked scores must equal C")
        if binary:
            threshold = manifests[key]["tasks"][task]["threshold"] if key in manifests else .5
            if key == "D":
                threshold = np.where(linked, threshold, manifests["C"]["tasks"][task]["threshold"])
            actual = {"at_threshold": _at_threshold(y, scores, threshold),
                      "at_0.5": classification_metrics(y, scores, .5),
                      "calibration_error": calibration_error(y, scores)}
        else:
            actual = regression_metrics(y, scores)
        compare(actual, official, f"{task}/{key}")
        metrics[key] = official
    if binary:
        frozen = manifests["C"]["tasks"][task]
        raw = {"raw": frame.C_raw.to_numpy(), "used_calibrated": frozen["scores_used"] == "calibrated",
               "calibrator": frozen["calibrator"]}
        compare(_brier_choice(y, raw), entry["brier_frozen_choice"], task)
    if "linked" in entry:
        measure = classification_metrics if binary else regression_metrics
        sub = {k: measure(y[linked], frame[k].to_numpy()[linked]) for k in "CD"}
        compare(dict(flights=int(linked.sum()), share=float(linked.mean()), **sub), entry["linked"], task)
    main = "average_precision" if binary else "mae_minutes"
    for pair, interval in entry["differences"].items():
        left, right = pair.split("_minus_")
        def value(method):
            row = metrics[method]
            return row.get("at_threshold", row)[main]
        compare(value(left) - value(right), interval["difference"], pair)


def table(title, subtitle, columns, rows):
    fig = plots.page(title, subtitle, False, max(3.25, 1.7 + len(rows) * .24), holdout=True)
    ax = fig.subplots()
    ax.set_axis_off()
    cells = ax.table(cellText=rows, colLabels=columns, cellLoc="center", bbox=(0, 0, 1, 1))
    cells.auto_set_font_size(False)
    cells.set_fontsize(8)
    for (i, j), cell in cells.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(plots.INK if i == 0 else "#eaf2f6" if i % 2 else "#f6f9fc")
        cell.set_text_props(color="white" if i == 0 else plots.INK, weight="bold" if i == 0 or j == 0 else "normal")
    fig.subplots_adjust(top=1 - .89 / fig.get_figheight(), bottom=.05, left=.02, right=.98)
    return fig


def summary(task, entry):
    binary = task != "delay_minutes"
    columns = ["AP", "ROC-AUC", "Brier", "Precision", "Recall", "F1"] if binary else ["MAE (min)", "RMSE (min)", "R²"]
    names = ["average_precision", "roc_auc", "brier", "precision", "recall", "f1"] if binary else ["mae_minutes", "rmse_minutes", "r2"]
    rows = []
    for method, policy in entry["methods"].items():
        m = policy.get("at_threshold", policy)
        rows.append([method, *[plots.fmt(m[x]) for x in names]])
    if "linked" in entry:
        for key in "CD":
            linked = entry["linked"][key]
            rows.append([key + " linked", *[plots.fmt(linked.get(x)) for x in names]])
    return table(plots.TITLES[task], f"All n={entry['eligible']:,} · N/A = unavailable" +
                 (f" · D uses C when unlinked · linked n={entry['linked']['flights']:,}" if "linked" in entry else ""), ["Method", *columns], rows)


def breakdown(task, groups):
    metric = "mae_minutes" if task == "delay_minutes" else "average_precision"
    rows = []
    for (kind, group), section in groups.groupby(["slice", "group"], sort=False):
        first = section.iloc[0]
        count = f"{first.flights:,}" + (" *" if first.low_sample else "")
        values = section.set_index("feature_set")[metric]
        rows.append([kind.replace("missing_weather", "weather"), group, count,
                     "—" if pd.isna(first.positive) else f"{int(first.positive):,}",
                     *["N/A" if pd.isna(v) else f"{v:.4f}" for v in values]])
    methods = ["A", "B", "C v2"] + ([] if task == "cancellation" else ["D policy"])
    return table(plots.TITLES[task] + " · " + ("MAE (min)" if metric == "mae_minutes" else "Average precision"),
                 "* Low sample · N/A undefined · Clock bins use local scheduled hours (descriptive only).",
                 ["Group", "Level", "Flights", "Positive", *methods], rows)


def generate(output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    bundles = verify()
    manifests = {k: json.loads(Path(v["manifest"]).read_text()) for k, v in bundles.items()}
    result = json.loads((OFFICIAL / "results.json").read_text())
    definition = manifests["C"]["slices"]
    data = cohort(definition)
    print("Cohort verified", flush=True)
    checks, slices, extra = {}, [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        root = Path(scratch)
        with PdfPages(root / "diagnostics.pdf") as pdf:
            def emit(name, fig):
                fig.savefig(root / (name + ".png"), dpi=320)
                pdf.savefig(fig, dpi=160)
                fig.clear()
                print(name, flush=True)

            for task, entry in result["tasks"].items():
                frame = read_task(task, entry, data)
                matched = data.loc[frame.index]
                audit(task, entry, frame, matched, manifests)
                print("Metrics verified", task, flush=True)
                checks[task] = digest(ARCHIVE / f"predictions_{task}.parquet")
                groups = _slices(task, TASKS[task]["kind"], matched, pd.to_datetime(frame.service_date),
                                 frame.y_true.to_numpy(), {k: frame[k].to_numpy() for k in entry["methods"]},
                                 manifests["C"]["tasks"][task].get("threshold"), definition)
                slices.extend(groups)
                hour = matched.scheduled_departure_hhmm.str[:2].astype(int) % 24
                for start in range(0, 24, 6):
                    subset = frame.loc[hour.between(start, start + 5)]
                    for key in sorted(entry["methods"].keys() & LABELS.keys()):
                        y = subset.y_true
                        positives = None if task == "delay_minutes" else int(y.sum())
                        value = (float((subset[key] - y).abs().mean()) if positives is None else
                                 classification_metrics(y, subset[key])["average_precision"])
                        extra.append(dict(task=task, slice="local hour", group=f"{start:02}–{start+5:02}",
                                          feature_set=key, flights=len(y), positive=positives,
                                          low_sample=(len(y) if positives is None else positives) < LOW_SAMPLE,
                                          average_precision=value if positives is not None else None,
                                          mae_minutes=value if positives is None else None))
                emit(task + "_comparison", summary(task, entry))
                if "linked" in entry:
                    eligible = entry["linked"]
                    names = (["mae_minutes", "rmse_minutes", "r2"] if task == "delay_minutes" else
                             ["average_precision", "roc_auc", "brier"])
                    units = ["MAE (min)", "RMSE (min)", "R²"] if task == "delay_minutes" else ["AP", "ROC-AUC", "Brier"]
                    pairs = []
                    for group, mask in (("Linked", matched.prior_link.eq(1)), ("Unlinked", matched.prior_link.eq(0))):
                        for method in "CD":
                            if group == "Linked":
                                metrics = eligible[method]
                            else:
                                measure = regression_metrics if task == "delay_minutes" else classification_metrics
                                metrics = measure(frame.loc[mask, "y_true"], frame.loc[mask, method])
                            pairs.append([group, method, f"{mask.sum():,}", *[plots.fmt(metrics[k]) for k in names]])
                    emit(task + "_matched", table(plots.TITLES[task] + " · Matched flights",
                         "D is the combined policy. Both methods use C on unlinked flights.",
                         ["Cohort", "Method", "Flights", *units], pairs))

                rows = [[key.replace("_minus_", " − "), *[f"{item[k]:.5f}" for k in ("difference", "ci_low", "ci_high")]]
                        for key, item in entry["differences"].items()]
                emit(task + "_intervals", table(plots.TITLES[task] + " · Paired differences",
                     "95% service-day bootstrap · archived intervals · " +
                     ("MAE in minutes" if task == "delay_minutes" else "Average precision"),
                     ["First − second", "Difference", "Lower", "Upper"], rows))
                for key, policy in entry["methods"].items():
                    m = policy.get("at_threshold", policy)
                    info = dict(label=LABELS.get(key, key), metrics=m, holdout=True)
                    if task == "delay_minutes":
                        fig = plots.regression(frame, frame[key].to_numpy(), info, False)
                    else:
                        info["decision"] = ("Frozen cutoff by link (D / C)" if key == "D" else
                                            f"Decision cutoff ≥ {m['threshold']:.4f}")
                        info["probabilities"] = {"archived": m}
                        fig = plots.classification(task, frame.assign(archived=frame[key]), frame[key].to_numpy(), info, False)
                    emit(task + "_" + key, fig)
                if task != "delay_minutes":
                    rows = []
                    for key, policy in entry["methods"].items():
                        m = policy["at_threshold"]
                        rule = ("/".join(f"{manifests[k]['tasks'][task]['threshold']:.5f}" for k in "DC")
                                if key == "D" else f"{m['threshold']:.5f}")
                        rows.append([key, rule, *[plots.fmt(m[k]) for k in ("precision", "recall", "f1")],
                                     plots.fmt(policy["at_0.5"]["f1"]), plots.fmt(policy["calibration_error"])])
                    emit(task + "_thresholds", table(plots.TITLES[task] + " · Frozen decisions",
                         ("D uses linked / unlinked thresholds. " if "linked" in entry else "") +
                         "ECE uses the frozen equal-count bins.",
                         ["Method", "Cutoff", "Precision", "Recall", "F1", "F1 at 0.5", "ECE"], rows))
            compare(_claims(result["tasks"]), result["claims"], "claims")
            keys = ["task", "slice", "group", "feature_set"]
            official = pd.read_csv(OFFICIAL / "slices.csv", dtype={"group": str}).set_index(keys).sort_index()
            computed = pd.DataFrame(slices).set_index(keys).sort_index()
            pd.testing.assert_frame_equal(computed[official.columns], official, check_dtype=False,
                                          rtol=1e-10, atol=1e-12)
            pd.DataFrame(extra).to_csv(root / "local_hours.csv", index=False)
            groups = pd.concat([official.reset_index(), pd.DataFrame(extra)], ignore_index=True)
            for task, subset in groups.groupby("task"):
                ordered = subset.sort_values("feature_set", kind="stable")
                emit(task + "_slices", breakdown(task, ordered))
        (root / "audit.json").write_text(json.dumps({"prediction_sha256": checks, "slices": len(official),
            "results_sha256": digest(OFFICIAL / "results.json"),
            "slices_sha256": digest(OFFICIAL / "slices.csv"),
            "run": result["run"], "manifests": result["manifests"],
            "bootstrap_resamples": result["bootstrap_resamples"], "figures": {
                p.name: digest(p) for p in sorted(root.glob("*.png"))}}, indent=2))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
