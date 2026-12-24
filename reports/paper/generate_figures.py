"""Figures, model-family tables, and error analysis from the archived local runs.

Needs the ignored artifacts and processed data, so the outputs are committed.

    python reports/paper/generate_figures.py --artifacts artifacts --processed data/processed
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score, precision_recall_curve

from generate_tables import ROOT, table

PAPER = Path(__file__).resolve().parent
COLORS = {"A": "#8a8a8a", "B": "#c08a2e", "C": "#176c97", "D": "#ad5324"}
FAMILIES = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost"}


def save(fig, name):
    fig.savefig(PAPER / "figures" / name, metadata={"CreationDate": None})
    plt.close(fig)


def style(axis):
    axis.tick_params(labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=.22)
    axis.set_axisbelow(True)


def ablation(results):
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.3), layout="constrained")
    panels = (("cancellation", "Cancellation AP"), ("delay_15", "Delay ≥15 min AP"),
              ("delay_minutes", "Delay MAE (min), lower is better"))
    for axis, (task, title) in zip(axes, panels):
        methods = results["tasks"][task]["methods"]
        keys = [k for k in "ABCD" if k in methods]
        values = [methods[k]["mae_minutes"] if task == "delay_minutes"
                  else methods[k]["at_threshold"]["average_precision"] for k in keys]
        bars = axis.bar(keys, values, color=[COLORS[k] for k in keys], width=.62)
        axis.bar_label(bars, fmt="%.2f" if task == "delay_minutes" else "%.3f", fontsize=7)
        axis.set_title(title, fontsize=8.5)
        axis.set_ylim(0, max(values) * 1.18)
        style(axis)
    save(fig, "holdout_ablation.pdf")


def curves(run):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.2), layout="constrained")
    for row, (task, title) in enumerate((("cancellation", "Cancellation"), ("delay_15", "Delay ≥15 min"))):
        frame = pd.read_parquet(run / f"predictions_{task}.parquet")
        y = frame["y_true"].to_numpy()
        precision_axis, reliability_axis = axes[row]
        for key in "ABCD":
            if key not in frame:
                continue
            scores = frame[key].to_numpy()
            precision, recall, _ = precision_recall_curve(y, scores)
            precision_axis.plot(recall, precision, color=COLORS[key], linewidth=1.2,
                                label=f"{key} (AP {average_precision_score(y, scores):.3f})")
            bins = np.array_split(np.argsort(scores, kind="stable"), 10)
            reliability_axis.plot([scores[b].mean() for b in bins], [y[b].mean() for b in bins], "o-",
                                  color=COLORS[key], markersize=3, linewidth=1, label=key)
        precision_axis.axhline(y.mean(), color="#555555", linestyle=":", linewidth=.9)
        precision_axis.set_title(f"{title}: precision–recall", fontsize=8.5)
        precision_axis.set_xlabel("Recall", fontsize=8)
        precision_axis.set_ylabel("Precision", fontsize=8)
        precision_axis.legend(fontsize=7)
        limit = max(line.get_xydata().max() for line in reliability_axis.lines) * 1.08
        reliability_axis.plot([0, limit], [0, limit], color="#555555", linestyle=":", linewidth=.9)
        reliability_axis.set_title(f"{title}: reliability (deciles)", fontsize=8.5)
        reliability_axis.set_xlabel("Mean predicted probability", fontsize=8)
        reliability_axis.set_ylabel("Observed rate", fontsize=8)
        reliability_axis.legend(fontsize=7)
        style(precision_axis)
        style(reliability_axis)
    save(fig, "holdout_curves.pdf")


def monthly(slices):
    fig, axis = plt.subplots(figsize=(3.45, 2.3), layout="constrained")
    chosen = slices[(slices.task == "delay_15") & (slices.slice == "month")]
    for key in "ABCD":
        part = chosen[chosen.feature_set == key].sort_values("group")
        axis.plot([g[5:] for g in part.group], part.average_precision, "o-", color=COLORS[key],
                  markersize=3, linewidth=1.1, label=key)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Month of 2023", fontsize=8)
    axis.set_ylabel("Delay ≥15 min AP", fontsize=8)
    axis.legend(fontsize=7, ncol=4, loc="upper left")
    style(axis)
    save(fig, "holdout_monthly.pdf")


def family_table(artifacts):
    rows = []
    for feature_set, run in (("C", "set-c-v2"), ("D", "set-d-v1")):
        squared = json.loads((artifacts / f"boosted-{run}" / "metrics.json").read_text())["tasks"]
        absolute = json.loads((artifacts / f"boosted-{run}-abs" / "metrics.json").read_text())["tasks"]
        for family, name in FAMILIES.items():
            row = [feature_set, name]
            for task, metrics, metric in (("cancellation", squared, "average_precision"),
                                          ("delay_15", squared, "average_precision"),
                                          ("delay_minutes", absolute, "mae_minutes")):
                if task not in metrics:
                    row += ["--", "--"]
                    continue
                windows = metrics[task]["families"][family]["metrics"]
                digits = 2 if metric == "mae_minutes" else 3
                row += [f"{windows[w][metric]:.{digits}f}"
                        for w in ("selection_2022_jan_jun", "aside_2022_jul_dec")]
            rows.append(row)
        if feature_set == "C":
            rows.append(None)
    return table("Boosted-tree families on 2022: January--June (selection) and July--December, raw scores. "
                 "AP higher and MAE (absolute-error fit) lower are better. Set D rows cover linked flights only, so compare them with each other, not with Set C.", "tab:families", "llrrrrrr",
                 "Set & Family & Canc. H1 & Canc. H2 & Delay H1 & Delay H2 & MAE H1 & MAE H2", rows, wide=True)


def param_table(artifacts):
    short = {"learning_rate": "lr", "n_estimators": "trees", "l2": "L2", "depth": "depth", "num_leaves": "leaves",
             "min_child_samples": "min leaf", "max_depth": "depth", "min_child_weight": "min wt"}
    rows = []
    for feature_set, run in (("C", "set-c-v2"), ("D", "set-d-v1")):
        for task, label, suffix in (("cancellation", "Canc.", ""), ("delay_15", "Delay", ""),
                                    ("delay_minutes", "Min.", "-abs")):
            tasks = json.loads((artifacts / f"boosted-{run}{suffix}" / "metrics.json").read_text())["tasks"]
            if task not in tasks:
                continue
            for family, name in FAMILIES.items():
                params = tasks[task]["families"][family]["best_params"]
                text = ", ".join(f"{short[k]} {v:.3g}" for k, v in params.items())
                rows.append([feature_set, label, name, text])
    return table("Selected hyperparameters for Sets C and D (lr: learning rate; min leaf: minimum samples per leaf; "
                 "min wt: minimum child weight). Sets A and B are recorded in the run files.", "tab:params",
                 "llll", "Set & Task & Family & Setting", rows, wide=True)


def error_tables(run, processed):
    predictions = pd.read_parquet(run / "predictions_delay_15.parquet").set_index("flight_id")
    legs = pd.concat(pq.read_table(path).to_pandas() for path in
                     (processed / "set-d-v1-all").glob("split=test/*/set_d.parquet")).set_index("flight_id")
    legs = legs.loc[predictions.index]
    thresholds = {key: json.loads((ROOT / "frozen" / name).read_text())["tasks"]["delay_15"]["threshold"]
                  for key, name in (("C", "freeze_manifest.json"), ("D", "freeze_manifest_set_d.json"))}
    linked = legs.prior_link == 1
    flagged = predictions.D >= np.where(linked, thresholds["D"], thresholds["C"])
    late = predictions.y_true == 1
    inbound = np.fmax(legs.prior_arr_delay, legs.prior_dep_delay)
    bad = (inbound >= 15) | (legs.prior_overdue_minutes >= 15)
    groups = (("Inbound $\\geq15$ min late", linked & bad),
              ("Inbound not late", linked & ~bad & inbound.notna()),
              ("Inbound not yet known", linked & ~bad & inbound.isna()),
              ("No linked inbound", ~linked))
    rows = [[name, f"{100 * group.mean():.1f}", f"{100 * late[group].mean():.1f}",
             f"{(flagged & late)[group].sum() / late[group].sum():.3f}",
             f"{(flagged & late)[group].sum() / flagged[group].sum():.3f}",
             f"{100 * late[group].sum() / late.sum():.1f}"] for name, group in groups]
    first = table("Set D delay alarms on the holdout by the state of the inbound aircraft at the cutoff. "
                  "Shares are percentages.", "tab:inbound", "lrrrrr",
                  "Group & Flights & Late & Recall & Precision & Of all late", rows, wide=True)

    hour = predictions.index.str.split("|").str[-1].str[:2].astype(int)
    band = np.asarray(pd.cut(hour, [-1, 8, 11, 15, 19, 24], labels=["00--08", "09--11", "12--15", "16--19", "20--23"]))
    rows = []
    for name in ("00--08", "09--11", "12--15", "16--19", "20--23"):
        group = band == name
        rows.append([name, f"{int(group.sum()):,}", f"{100 * late[group].mean():.1f}",
                     f"{average_precision_score(late[group], predictions.C[group]):.3f}",
                     f"{average_precision_score(late[group], predictions.D[group]):.3f}"])
    second = table("Delay $\\geq15$ on the holdout by scheduled local departure hour.", "tab:hour", "lrrrr",
                   "Hours & Flights & Late (\\%) & AP C & AP D", rows)
    return first + "\n\n" + second


SHAP_PANELS = (("global_C_cancellation", "Cancellation, Set C (log-odds)"),
               ("global_D_delay_15", "Delay 15+ min, Set D (log-odds)"),
               ("global_D_delay_minutes", "Delay minutes, Set D (minutes)"))
SHAP_LABELS = {
    "carrier_24h_cancel_rate": "Carrier cancel rate, 24 h", "route_28d_cancel_rate": "Route cancel rate, 28 d",
    "origin_3h_cancel_rate": "Origin cancel rate, 3 h", "origin_3h_delay15_rate": "Origin delay rate, 3 h",
    "origin_3h_mean_delay_minutes": "Origin mean delay, 3 h", "route_28d_delay15_rate": "Route delay rate, 28 d",
    "carrier_24h_delay15_rate": "Carrier delay rate, 24 h", "prior_dep_delay": "Previous leg departure delay",
    "prior_arr_delay": "Previous leg arrival delay", "prior_turn_minutes": "Scheduled turnaround",
    "prior_overdue_minutes": "Previous leg overdue", "carrier_dot_id": "Carrier",
    "destination_wx_precip_1h_mm": "Destination rain, 1 h", "destination_elevation_m": "Destination elevation",
    "minute_of_day": "Departure time of day", "origin": "Origin airport",
}


def shap_figure(explanations):
    """Mean absolute SHAP of the frozen models on 128 flights of 2023 per panel."""
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.3))
    for ax, (name, title) in zip(axes, SHAP_PANELS):
        values = pd.read_csv(explanations / f"{name}.csv", index_col="flight_id")
        top = values.abs().mean().nlargest(6)[::-1]
        ax.barh([SHAP_LABELS.get(c, c) for c in top.index], top.values, color="#22707f")
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(PAPER / "figures" / "holdout_shap.pdf")
    plt.close(fig)


def learning_figure(path):
    """Development learning curves from the reporting.learning output."""
    series = json.loads(path.read_text())["series"]
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.1), layout="constrained", sharex=True)
    panels = (("cancellation", "Cancellation AP"), ("delay_15", "Delay ≥15 min AP"),
              ("delay_minutes", "Delay MAE (min), lower is better"))
    for axis, (task, title) in zip(axes, panels):
        for item in (s for s in series if s["task"] == task):
            key = item["feature_set"]
            axis.plot([p["percent"] for p in item["points"]], [p["score"] for p in item["points"]], "o-",
                      color=COLORS[key], markersize=3, linewidth=1.1, label=f"Set {key}")
        axis.set_title(title, fontsize=8.5)
        axis.set_ylim(0, max(line.get_ydata().max() for line in axis.lines) * 1.2)
        axis.legend(fontsize=7, ncol=2, loc="lower right")
        style(axis)
    axes[-1].set_xticks([10, 25, 50, 100])
    axes[-1].set_xlabel("Share of 2019–2021 training flights (%)", fontsize=8)
    save(fig, "learning_curves.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    args = parser.parse_args()
    run = args.artifacts / "holdout-2023"
    reports = ROOT / "reports" / "holdout-2023"
    ablation(json.loads((reports / "results.json").read_text()))
    curves(run)
    shap_figure(args.artifacts / "shap-2023")
    monthly(pd.read_csv(reports / "slices.csv"))
    learning_figure(args.artifacts / "development-17" / "learning-curves" / "learning_curves.json")
    (PAPER / "tables" / "family_tables.tex").write_text(
        "% Generated by generate_figures.py from the archived 2022 runs.\n" + family_table(args.artifacts) + "\n")
    (PAPER / "tables" / "param_tables.tex").write_text(
        "% Generated by generate_figures.py from the archived 2022 runs.\n" + param_table(args.artifacts) + "\n")
    (PAPER / "tables" / "error_tables.tex").write_text(
        "% Generated by generate_figures.py from the archived holdout predictions.\n"
        + error_tables(run, args.processed) + "\n")


if __name__ == "__main__":
    main()
