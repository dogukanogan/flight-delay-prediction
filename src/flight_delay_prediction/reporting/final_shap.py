"""Native contributions for sampled archived scores and a validation-only fallback."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from ..__main__ import DEFAULT_CONFIG
from ..data.replay import ReplayStore
from ..data.study import load_study_config
from ..models.explain import explain_flight, explain_model
from .archives import digest
from .final import cohort, read_task
from .frozen import DIRECTORIES, OFFICIAL, verify, services
from .replay_check import examples
from .shap_report import read_rows, global_figure, local_figure, explanation_metadata


def selection(frames, data, missing, size):
    minutes = frames["delay_minutes"]
    canceled = frames["cancellation"]
    eligible = minutes.loc[~minutes.index.isin(missing)]
    linked = data.prior_link.reindex(eligible.index).eq(1)
    errors = (eligible.D - eligible.y_true).abs()
    severe = eligible.loc[linked & (eligible.y_true >= 60)].y_true.idxmax()
    cases = {
        "ordinary": (eligible.loc[linked & (eligible.y_true < 15)].index[0], "delay_15"),
        "severe": (severe, "delay_minutes"),
        "canceled": (canceled.loc[(canceled.y_true == 1) & ~canceled.index.isin(missing)].index[0], "cancellation"),
        "large_error": (errors.drop(severe).idxmax(), "delay_minutes"),
        "linked": (eligible.loc[linked & eligible.y_true.between(15, 59)].index[0], "delay_15"),
        "unlinked": (eligible.loc[~linked].index[0], "delay_minutes"),
    }
    rng = np.random.default_rng(42)
    groups = {}
    for task, frame in frames.items():
        available = frame.index.difference(missing).sort_values()
        paths = {"C": available}
        if task != "cancellation":
            mask = data.prior_link.loc[available].eq(1).to_numpy()
            paths = {"D": available[mask], "C": available[~mask]}
        paths.update(A=available, B=available)
        for key, ids in paths.items():
            groups[task, key] = rng.choice(ids.to_numpy(), min(size, len(ids)), replace=False).tolist()
    return cases, groups


def collect(keys):
    rows = {}
    for key in ("features", "weather", "set_c", "set_d"):
        folder = DIRECTORIES[key]
        if key in ("set_c", "set_d"):
            folder = folder.with_name(folder.name + "-all")
        rows[key] = read_rows(folder, key + ".parquet", keys, "test")
        if set(rows[key]) != keys:
            raise ValueError(f"Missing archive inputs for {key}")
    prepared = {}
    for flight in keys:
        prepared[flight] = (rows["features"][flight], dict(weather=rows["weather"][flight],
                             context=rows["set_c"][flight], prior=rows["set_d"][flight]))
    return prepared


def generate(output, size):
    if size < 1 or output.exists() or output.is_symlink():
        raise ValueError("Use a positive sample size and a new output directory.")
    bundles = verify()
    models = services(bundles)
    service = models["D"]
    result = json.loads((OFFICIAL / "results.json").read_text())
    definition = json.loads(Path(bundles["C"]["manifest"]).read_text())["slices"]
    data = cohort(definition)
    frames = {task: read_task(task, entry, data) for task, entry in result["tasks"].items()}
    missing = data.index[data[definition["missing_weather"]["columns"]].any(axis=1)]
    cases, groups = selection(frames, data, missing, size)
    keys = {flight for ids in groups.values() for flight in ids} | {flight for flight, _ in cases.values()}
    inputs = collect(keys)
    report = {"seed": 42, "requested_per_route": size, "excluded_missing_weather": len(missing),
              "manifests": result["manifests"], "results_sha256": digest(OFFICIAL / "results.json"),
              "interpretation": "Model associations only. Raw log-odds precede calibration. Minutes precede clipping.",
              "figures": {}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        root = Path(scratch)
        with PdfPages(root / "shap.pdf") as pdf:
            def emit(name, e, ids, period, observed=None):
                if name.startswith("global"):
                    fig = global_figure(e, False)
                else:
                    fig = local_figure(e, name, False, observed)
                fig.get_layout_engine().set(rect=(0, .05, 1, .85))
                fig.text(.98, .012, period + " · descriptive only", ha="right", fontsize=7)
                image = root / (name + ".png")
                fig.savefig(image, dpi=320)
                pdf.savefig(fig, dpi=200)
                fig.clear()
                pd.DataFrame(e.contributions, columns=e.features.columns, index=ids).rename_axis(
                    "flight_id").to_csv(root / (name + ".csv"))
                metadata = explanation_metadata(e)
                if period.startswith("2023"):
                    # The archive stores final scores only, so an independent raw
                    # margin error cannot be measured after clipping.
                    metadata.pop("max_additivity_error", None)
                    metadata["archive_link_checked"] = True
                report["figures"][name] = dict(
                    metadata, ids=ids, cohort=period, page=pdf.get_pagecount(),
                    sha256=digest(image), observed=observed)
                print(name, flush=True)

            def archived(task, ids, expected):
                """Use only the archived policy column and the native contribution API."""
                frames_for_model = []
                selected = models[expected] if expected in ("A", "B") else service
                for flight in ids:
                    row, options = inputs[flight]
                    if expected == "A":
                        options = {}
                    elif expected == "B":
                        options = {"weather": options["weather"]}
                    model, frame, fallback, _, _ = selected.prepare_task(task, row, **options)
                    if fallback or model.feature_set != expected:
                        raise ValueError("Replay path differs from the archive.")
                    frames_for_model.append(frame)
                policy = "D" if expected in ("C", "D") and task != "cancellation" else expected
                scores = frames[task].loc[ids, policy].to_numpy()
                return explain_model(model, pd.concat(frames_for_model, ignore_index=True), archived=scores)

            for (task, key), ids in groups.items():
                cohort_name = {"A": "schedule ablation", "B": "weather ablation", "D": "linked delays",
                               "C": "all links" if task == "cancellation" else "unlinked delays"}[key]
                emit(f"global_{key}_{task}", archived(task, ids, key), ids, "2023 · " + cohort_name)
            for case, (flight, task) in cases.items():
                key = "C" if task == "cancellation" or data.at[flight, "prior_link"] == 0 else "D"
                e = archived(task, [flight], key)
                emit(case, e, [flight], "2023 holdout", float(frames[task].at[flight, "y_true"]))

            # The official batch retained weather flags. Only interactive replay
            # uses A here. Explain its archived validation score on a separate page.
            store = ReplayStore(load_study_config(DEFAULT_CONFIG), **DIRECTORIES)
            flight = examples()["missing"]
            row, wx, context = store.inputs(flight, "C")
            e = explain_flight(service, "cancellation", row, weather=wx, context=context, prior=store.prior_leg(flight))
            scores = Path(bundles["A"]["manifest"]).parent / "scores_2022_cancellation.parquet"
            saved = pd.read_parquet(scores, filters=[("flight_id", "=", flight)])
            if not e.fallback_used or not np.isclose(e.prediction[0], saved.iloc[0]["calibrated" if e.calibrated else "raw"]):
                raise ValueError("Fallback mismatch")
            emit("missing_weather", e, [flight], "2022 validation replay", float(saved.iloc[0].y_true))
        (root / "shap_metadata.json").write_text(json.dumps(report, indent=2))
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    generate(args.output, args.size)
