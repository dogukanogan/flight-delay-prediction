"""Generate traceable July–December 2022 validation figures without reading test data."""

import argparse
import json
import shlex
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from ..data.labels import DELAY_THRESHOLD_MINUTES
from ..evaluation.holdout import FEATURE_SETS
from ..models.baselines import TASKS
from ..models.boosted import FAMILIES
from ..models.train_baselines import _git_commit
from . import figures
from .analysis import comparisons, group_metrics, intervals, learning_curve, learning_data, metrics
from .archives import Archive, START, END, digest, weather_flags


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="Primary freeze or boosted directory/manifest.")
    p.add_argument("--also", type=Path, nargs="+", default=[], help="Other sets, raw runs and/or baselines.")
    p.add_argument("--family", choices=FAMILIES, help="Preselected family for a multi-family raw primary.")
    p.add_argument("--intervals", type=Path, nargs="+", default=[], help="Existing compare-runs comparison.json files.")
    p.add_argument("--weather", type=Path, help="Validation weather flags and optional learning inputs.")
    p.add_argument("--learn", action="store_true", help="Refit nested train subsets using fixed parameters.")
    p.add_argument("--features", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--set-c", type=Path)
    p.add_argument("--fractions", type=float, nargs="+", default=[.1, .25, .5, 1.0])
    p.add_argument("--synthetic", action="store_true", help="Mark every figure as a synthetic fixture.")
    p.add_argument("--output", type=Path, help="New directory, default reports/figures/validation/<run>.")
    return p


def generate(args, command):
    runs = [Archive(path) for path in (args.run, *args.also)]
    primary = runs[0]
    if primary.baseline or set(primary.meta["tasks"]) != set(TASKS):
        raise ValueError("Primary must be a boosted or freeze archive with all three tasks.")
    if any(run.dataset != primary.dataset for run in runs):
        raise ValueError("Mismatched label manifest hashes.")
    keys = [(run.feature, run.frozen, run.baseline) for run in runs]
    if len(set(keys)) != len(keys):
        raise ValueError("Supply at most one archive per feature set and run type.")
    synthetic = args.synthetic or any((r.root.parent / "SYNTHETIC").exists() or
                                      (r.root.parent / "replay.json").is_file() and
                                      json.loads((r.root.parent / "replay.json").read_text()).get("synthetic")
                                      for r in runs)
    output = args.output or Path("reports/figures/validation") / primary.root.name
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not all(0 < f <= 1 for f in args.fractions) or len(set(args.fractions)) < 2:
        raise ValueError("Supply at least two distinct training fractions in (0, 1].")
    archived = [json.loads(path.read_text()) for path in args.intervals]
    weather = weather_flags(args.weather) if args.weather else None
    airports = primary.meta.get("slices", {}).get("airport", {}).get("airports")
    if args.weather:
        weather_meta = primary.meta.get("weather") or primary.meta["dataset"].get("weather")
        if weather_meta:
            panel = json.loads((args.weather / "weather_report.json").read_text())
            for field in ("weather_sha256", "report_lag_minutes", "max_age_minutes", "stale_after_minutes"):
                if field in weather_meta and panel[field] != weather_meta[field]:
                    raise ValueError(f"Weather metadata mismatch: {field}")
    training = learning_data(primary, args) if args.learn else None
    seed = primary.meta["seed"]
    report = {
        "command": command, "commit": _git_commit(), "synthetic": synthetic, "split": "validation",
        "window": [START, END], "holdout_used": False, "seed": seed,
        "environment": {pkg: version(pkg) for pkg in ("numpy", "pandas", "matplotlib", "scikit-learn",
                                                       "catboost", "xgboost", "lightgbm", "pyarrow")},
        "learning": {"train": "2019–2021", "fractions": args.fractions, "scores": "raw"} if args.learn else None,
        "sources": [run.source for run in runs],
        "validation_days": "origin-local service date",
        "weather_metadata": digest(args.weather / "weather_report.json") if args.weather else None,
        "interval_sources": {str(p): digest(p) for p in args.intervals},
        "unavailable_sets": [s for s in FEATURE_SETS if not any(r.feature == s and not r.baseline for r in runs)],
        "limitations": ["Validation overlaps calibration and threshold selection.", "Set D excluded.",
                        "No independent pandemic comparison in this window."],
        "tasks": {}, "figures": {},
    }
    if training:
        dates = training[0].service_date
        report["learning"]["observed_training_dates"] = [str(dates.min()), str(dates.max())]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, mpl.rc_context({
        "font.size": 8, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": figures.INK,
        "axes.labelsize": 8, "axes.labelcolor": figures.INK, "legend.fontsize": 7,
        "pdf.fonttype": 42, "axes.spines.right": False, "axes.spines.top": False,
    }):
        root = Path(temp) / "report"
        root.mkdir()
        with PdfPages(root / "diagnostics.pdf", metadata={"CreationDate": None}) as pdf:
            def emit(name, fig):
                filename = name + ".png"
                fig.savefig(root / filename, dpi=320, metadata={"Description": command})
                pdf.savefig(fig, dpi=320)
                report["figures"][filename] = {"page": pdf.get_pagecount(), "sha256": digest(root / filename)}
                fig.clear()

            targets = {}
            for task, spec in TASKS.items():
                frame = primary.read(task)
                targets[task] = frame.y_true
                policy = primary.selection(task, args.family)
                scores = frame[policy["column"]].to_numpy(float)
                label = f"Set {primary.feature} · {policy['family']}"
                comparison = comparisons(task, frame, runs, args.family)
                info = {
                    "validation_days": int(frame.service_date.nunique()),
                    "policy": policy, "label": label,
                    "metrics": metrics(task, frame.y_true, scores, policy["threshold"]),
                    "comparisons": comparison,
                    "intervals": intervals(task, frame, comparison, runs, archived),
                    "groups": group_metrics(task, frame, scores, airports, weather),
                }
                report["tasks"][task] = info
                if spec["kind"] == "classification":
                    if not primary.frozen:
                        frame["raw"] = scores
                    names = ["raw"]
                    if primary.meta["tasks"][task].get("calibrator"):
                        names.append("calibrated")
                    info["label"] += " · " + (policy["column"] if primary.frozen else "raw")
                    info["probabilities"] = {k: metrics(task, frame.y_true, frame[k]) for k in names}
                    emit(task, figures.classification(task, frame, scores, info, synthetic))
                else:
                    emit(task, figures.regression(frame, scores, info, synthetic))
                emit(task + "_models", figures.comparison(task, info, synthetic))
                if info["intervals"]:
                    emit(task + "_paired", figures.paired(task, info, synthetic))
                groups = info["groups"]
                for start in range(0, len(groups), 36):
                    suffix = f"_{start // 36 + 1}" if len(groups) > 36 else ""
                    page = {**info, "groups": groups[start:start + 36]}
                    emit(task + "_groups" + suffix, figures.subgroup(task, page, synthetic))
                if training:
                    info["learning"] = learning_curve(task, frame, policy, training, seed, args.fractions)
            minutes = targets["delay_minutes"]
            if (not minutes.index.equals(targets["delay_15"].index)
                    or not np.array_equal(minutes >= DELAY_THRESHOLD_MINUTES, targets["delay_15"])
                    or not targets["cancellation"].reindex(minutes.index).eq(0).all()):
                raise ValueError("Delay labels must agree and belong to operated flights.")
            if training:
                emit("learning", figures.learning(report["tasks"], synthetic))
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        root.rename(output)
    return output


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    args = p.parse_args(argv)
    try:
        output = generate(args, shlex.join(["python", "-m", "flight_delay_prediction.reporting", *argv]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(f"Validation report: {output}")


if __name__ == "__main__":
    main()
