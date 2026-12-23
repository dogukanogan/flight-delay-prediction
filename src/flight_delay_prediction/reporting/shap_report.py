"""Generate sampled native SHAP reports from trusted artifacts and archived scores."""

import argparse
import json
import shlex
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from ..models.baselines import TASKS
from ..models.explain import ATOL, RTOL, explain_flight, explain_model
from ..models.inference import InferenceService
from .archives import Archive, START, END, check_values, digest

TASK_LABELS = {"cancellation": "Cancellation", "delay_15": "Delay ≥15 min if operated",
               "delay_minutes": "Delay minutes if operated"}


def load_services(args):
    fallback = None
    if args.fallback:
        if not args.fallback_sha256:
            raise ValueError("--fallback requires an independently trusted manifest digest.")
        fallback = InferenceService(args.fallback, trusted_manifest_sha256=args.fallback_sha256)
    families = dict(zip(TASKS, args.families)) if args.families else None
    return InferenceService(args.manifest, trusted_manifest_sha256=args.sha256,
                            families=families, fallback=fallback)


def archived_scores(args, service):
    archive = Archive(args.manifest)
    if args.scored_results is None:
        frames = {}
        for task, model in service.models.items():
            frame = archive.read(task)
            policy = archive.selection(task, model.family)
            frames[task] = frame[["y_true", policy["column"]]].rename(columns={policy["column"]: "score"})
        return frames, archive.source, "validation", START, END
    # Reserved for a future approved final scoring run. Require an existing
    # scored archive bound to the exact frozen manifest before reading scores.
    result = json.loads(args.scored_results.read_text())
    if (not args.allow_holdout or not archive.frozen or result.get("holdout_used") is not True
            or result.get("split") != "test" or result.get("run") != "holdout_2023"
            or result["manifests"][service.feature_set]["sha256"] != service.version):
        raise ValueError("Final explanations require explicit holdout authorization and matching archived results.")
    frames, files = {}, {}
    for task in TASKS:
        path = args.scored_results.parent / f"predictions_{task}.parquet"
        frame = pd.read_parquet(path, columns=["flight_id", "service_date", "y_true", service.feature_set])
        dates = pd.to_datetime(frame.service_date)
        if (not dates.between("2023-01-01", "2023-08-31").all()
                or not (dates.dt.strftime("%Y-%m-%d") == frame.flight_id.str[:10]).all()
                or not frame.flight_id.is_unique or len(frame) != result["tasks"][task]["eligible"]):
            raise ValueError("Invalid final cohort.")
        classifier = TASKS[task]["kind"] == "classification"
        check_values(frame.y_true, binary=classifier)
        check_values(frame[service.feature_set], probability=classifier)
        frames[task] = frame.set_index("flight_id")[["y_true", service.feature_set]].rename(
            columns={service.feature_set: "score"}).sort_index()
        files[path.name] = digest(path)
    return frames, {"manifest": archive.source, "results_sha256": digest(args.scored_results),
                    "files": files}, "test", "2023-01-01", "2023-08-31"


def read_rows(directory, filename, ids, split):
    """Read only requested IDs from explicit service-month partitions."""
    if directory is None:
        return {}
    rows = {}
    for month in sorted({key[:7] for key in ids}):
        keys = [key for key in ids if key.startswith(month)]
        path = directory / f"split={split}/service_month={month}" / filename
        if not path.is_file():
            continue
        table = ds.dataset(path, format="parquet").to_table(filter=ds.field("flight_id").isin(keys))
        for row in table.to_pylist():
            key = row["flight_id"]
            if key in rows:
                raise ValueError(f"Duplicate flight ID in {filename}: {key}")
            rows[key] = row
    return rows


def missing_ids(args, ids, split):
    """Read just the weather flags over the archived cohort's months."""
    if args.weather is None:
        return set(ids)
    missing = set(ids)
    for month in sorted({key[:7] for key in ids}):
        path = args.weather / f"split={split}/service_month={month}/weather.parquet"
        if not path.is_file():
            continue
        table = ds.dataset(path, format="parquet").to_table(
            columns=["flight_id", "origin_wx_missing", "destination_wx_missing"])
        frame = table.to_pandas()
        if not frame.flight_id.is_unique:
            raise ValueError("Duplicate weather IDs.")
        for col in ("origin_wx_missing", "destination_wx_missing"):
            check_values(frame[col], binary=True)
        available = frame.loc[~(frame.origin_wx_missing.astype(bool) |
                                frame.destination_wx_missing.astype(bool)), "flight_id"]
        missing.difference_update(available)
    return missing


def choose_cases(frames, missing):
    minutes = frames["delay_minutes"]
    cancel = frames["cancellation"]
    # Cases are defined from archived outcomes, never supplied to the explainer.
    operated = minutes.loc[~minutes.index.isin(missing)]
    canceled = cancel.loc[(cancel.y_true == 1) & ~cancel.index.isin(missing)]
    cases = {}

    def pick(name, frame, task):
        if not frame.empty:
            cases[name] = (frame.index[0], task)

    pick("ordinary", operated.loc[operated.y_true < 15].sort_values("y_true", kind="stable"), "delay_15")
    pick("severe", operated.loc[operated.y_true >= 60].sort_values("y_true", ascending=False, kind="stable"),
         "delay_minutes")
    pick("canceled", canceled, "cancellation")
    errors = (operated.score - operated.y_true).abs().sort_values(ascending=False, kind="stable")
    pick("mispredicted", operated.loc[errors.index[errors >= 15]], "delay_minutes")
    pick("missing_weather", cancel.loc[cancel.index.isin(missing)], "cancellation")
    return cases


def explanation_metadata(explanation):
    data = asdict(explanation)
    for key in ("features", "contributions", "expected", "raw_output", "prediction"):
        del data[key]
    data["feature_names"] = list(explanation.features)
    data["max_additivity_error"] = float(np.max(np.abs(explanation.expected +
        explanation.contributions.sum(axis=1) - explanation.raw_output)))
    return data


def figure(title, subtitle, synthetic):
    fig = Figure(figsize=(7.16, 4.8), layout="constrained")
    fig.suptitle(("Synthetic fixture · " if synthetic else "") + title, fontsize=12, weight="bold")
    fig.text(.02, .92, subtitle, fontsize=8, color="#42566a")
    return fig


def global_figure(explanation, synthetic):
    e = explanation
    importance = np.mean(abs(e.contributions), axis=0)
    order = np.argsort(importance, kind="stable")[-15:]
    names = e.features.columns[order]
    fig = figure(TASK_LABELS[e.task] + " · Global TreeSHAP",
                 f"Set {e.feature_set} · {e.family} · n={len(e.features)} · {e.scale}", synthetic)
    ax, summary = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.35]})
    ax.barh(range(len(order)), importance[order], color="#247c89")
    ax.set_yticks(range(len(order)), names, fontsize=7)
    ax.set_xlabel("Mean |SHAP|", fontsize=9)
    # Distribution summary uses neutral points. Categories have no ordinal
    # meaning, so a low-to-high feature-value color scale would mislead.
    rng = np.random.default_rng(42)
    for i, j in enumerate(order):
        summary.scatter(e.contributions[:, j], i + rng.uniform(-.22, .22, len(e.features)),
                        s=5, alpha=.45, color="#176c97", linewidths=0, rasterized=True)
    summary.axvline(0, color="#65778a", lw=.8)
    summary.set_yticks(range(len(order)), [])
    summary.set_xlabel(f"SHAP contribution ({e.scale})", fontsize=9)
    for axis in (ax, summary):
        axis.grid(axis="x", alpha=.18)
        axis.set_axisbelow(True)
    fig.get_layout_engine().set(rect=(0, 0, 1, .90))
    return fig


def local_figure(e, case, synthetic, observed=None):
    index = np.argsort(abs(e.contributions[0]), kind="stable")[::-1]
    top = index[:12]
    values = list(e.contributions[0, top])
    def display(value):
        if pd.isna(value):
            return "missing"
        return f"{value:.4g}" if isinstance(value, (int, float, np.number)) else str(value)

    names = [f"{name} = {display(e.features.iloc[0][name])}" for name in e.features.columns[top]]
    if len(index) > len(top):
        values.append(float(e.contributions[0, index[12:]].sum()))
        names.append(f"Other {len(index)-12} features")
    fig = figure(TASK_LABELS[e.task] + " · " + case.replace("_", " ").title(),
                 f"Set {e.feature_set} · {e.family} · {e.scale}" +
                 (" · schedule fallback" if e.fallback_used else "") +
                 (f" · observed {observed:g} / prediction {e.prediction[0]:.3g}" if observed is not None else ""),
                 synthetic)
    ax = fig.subplots()
    start = float(e.expected[0])
    for i, value in enumerate(values):
        ax.barh(i, value, left=start, color="#b75c27" if value < 0 else "#247c89")
        start += value
    ax.axvline(e.expected[0], color="#65778a", linestyle="--", label=f"Base {e.expected[0]:.3g}")
    ax.axvline(e.raw_output[0], color="#17283b", label=f"Output {e.raw_output[0]:.3g}")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(e.scale)
    ax.legend(fontsize=8, loc="best")
    fig.get_layout_engine().set(rect=(0, 0, 1, .90))
    return fig


def generate(args, command):
    if args.sample_size < 1:
        raise ValueError("Sample size must be positive.")
    if args.scored_results and not args.allow_holdout:
        raise ValueError("Final scoring input requires explicit authorization.")
    service = load_services(args)
    frames, source, split, start, end = archived_scores(args, service)
    output = args.output
    if output.exists():
        raise FileExistsError(f"Choose a fresh report directory: {output}")
    ids = frames["cancellation"].index
    minutes = frames["delay_minutes"]
    delay = frames["delay_15"]
    if (not minutes.index.equals(delay.index)
            or not np.array_equal(minutes.y_true >= 15, delay.y_true)
            or not frames["cancellation"].y_true.reindex(minutes.index).eq(0).all()):
        raise ValueError("Delay cohorts or cancellation labels disagree.")
    missing = missing_ids(args, ids, split) if service.weather else set()
    cases = choose_cases(frames, missing)
    if service.weather and service.fallback is None and missing:
        raise ValueError("Weather unavailable. Supply a compatible Set A fallback for missing-weather explanations.")
    rng = np.random.default_rng(args.seed)
    samples = {}
    for task, table in frames.items():
        eligible = table.index[~table.index.isin(missing)]
        samples[task] = sorted(rng.choice(eligible, size=min(len(eligible), args.sample_size), replace=False))
    keys = set().union(*samples.values(), (key for key, task in cases.values()))
    schedules = read_rows(args.features, "features.parquet", keys, split)
    weather = read_rows(args.weather, "weather.parquet", keys, split) if service.weather else {}
    context = read_rows(args.set_c, "set_c.parquet", keys, split) if service.feature_set in ("C", "A+C") else {}
    synthetic = args.synthetic or (args.manifest.parent.parent / "SYNTHETIC").is_file()
    report = {"source": source, "manifest_sha256": service.version,
              "fallback_manifest_sha256": service.fallback.version if service.fallback else None,
              "command": command, "split": split, "window": [start, end], "synthetic": synthetic,
              "seed": args.seed, "sample_size_requested_per_task": args.sample_size,
              "versions": {pkg: version(pkg) for pkg in ("catboost", "xgboost", "lightgbm",
                                                        "numpy", "pandas", "matplotlib")},
              "feature_paths": {"schedule": str(args.features), "weather": str(args.weather),
                                "context": str(args.set_c)},
              "background": "Native tree path reference statistics in the fitted model; no external background.",
              "additivity_tolerance": {"atol": ATOL, "rtol": RTOL},
              "interpretation": "Model behavior, not real-world causation. Classifier margins precede calibration; regression precedes clipping.",
              "global": {}, "local": {}, "figures": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "report"
        root.mkdir()
        with PdfPages(root / "shap.pdf", metadata={"CreationDate": None}) as pdf:
            def emit(name, fig):
                path = root / (name + ".png")
                fig.savefig(path, dpi=320)
                pdf.savefig(fig, dpi=320)
                report["figures"][path.name] = {"page": pdf.get_pagecount(), "sha256": digest(path)}
                fig.clear()

            for task, sample in samples.items():
                if not sample:
                    report["global"][task] = {"unavailable": "No eligible primary-path flights"}
                    continue
                prepared, kept = [], []
                for key in sample:
                    selected, frame, _, _ = service.prepare(schedules[key], weather=weather.get(key),
                                                            context=context.get(key))
                    if selected is service:
                        prepared.append(frame)
                        kept.append(key)
                if not kept:
                    report["global"][task] = {"unavailable": "All sampled rows routed to fallback"}
                    continue
                e = explain_model(service.models[task], pd.concat(prepared, ignore_index=True))
                if not np.allclose(e.prediction, frames[task].loc[kept, "score"], atol=1e-3, rtol=1e-5):
                    raise ValueError(f"Archived predictions differ from loaded {task} model.")
                info = explanation_metadata(e)
                info.update(sample_ids=kept, requested_ids=sample, sample_size=len(kept),
                            eligible_primary_candidates=len(frames[task]) - int(frames[task].index.isin(missing).sum()),
                            mean_absolute_shap=np.mean(abs(e.contributions), axis=0).tolist())
                report["global"][task] = info
                np.savez_compressed(root / f"{task}_values.npz", contributions=e.contributions,
                                    expected=e.expected, raw_output=e.raw_output, prediction=e.prediction)
                feature_path = root / f"{task}_encoded.csv"
                e.features.assign(flight_id=kept).to_csv(feature_path, index=False)
                info["values_sha256"] = digest(root / f"{task}_values.npz")
                info["encoded_sha256"] = digest(feature_path)
                emit(task + "_global", global_figure(e, synthetic))
            for name in ("ordinary", "severe", "canceled", "mispredicted", "missing_weather"):
                if name not in cases:
                    report["local"][name] = {"unavailable": "No eligible validation case"}
                    continue
                key, task = cases[name]
                e = explain_flight(service, task, schedules[key], weather=weather.get(key), context=context.get(key))
                archived = float(frames[task].loc[key, "score"])
                if not e.fallback_used and not np.isclose(e.prediction[0], archived, atol=1e-3, rtol=1e-5):
                    raise ValueError(f"Archived prediction differs for {name}.")
                info = explanation_metadata(e)
                info.update(flight_id=key, observed=float(frames[task].loc[key, "y_true"]),
                            archived_primary_score=archived, prediction=float(e.prediction[0]),
                            expected=float(e.expected[0]), raw_output=float(e.raw_output[0]),
                            contributions=e.contributions[0].tolist(),
                            encoded_values=json.loads(e.features.to_json(orient="records"))[0])
                report["local"][name] = info
                emit(name + "_local", local_figure(e, name, synthetic, info["observed"]))
        (root / "shap_metadata.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        root.rename(output)
    return output


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--fallback", type=Path)
    p.add_argument("--fallback-sha256")
    p.add_argument("--families", nargs=3, choices=("catboost", "xgboost", "lightgbm"),
                   help="Development families in cancellation, delay_15, delay_minutes order.")
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--weather", type=Path)
    p.add_argument("--set-c", type=Path)
    p.add_argument("--sample-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--scored-results", type=Path, help="Future final results.json from approved scoring.")
    p.add_argument("--allow-holdout", action="store_true", help="Only after final evaluation authorization.")
    return p


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = parser()
    try:
        print(generate(p.parse_args(argv), shlex.join(["python", "-m",
              "flight_delay_prediction.reporting.shap_report", *argv])))
    except (ValueError, OSError, KeyError, LookupError, ImportError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
