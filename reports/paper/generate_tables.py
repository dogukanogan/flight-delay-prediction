"""Generate the holdout LaTeX tables from the committed results and frozen manifests."""

import csv
import json
from pathlib import Path

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parents[1]
RESULTS = ROOT / "reports" / "holdout-2023"
FILES = {"A": "freeze_manifest_set_a.json", "B": "freeze_manifest_set_b.json",
         "C": "freeze_manifest.json", "D": "freeze_manifest_set_d.json"}
TASKS = {"cancellation": "Cancellation", "delay_15": r"Delay $\geq15$", "delay_minutes": "Delay minutes"}
METHODS = {"prevalence": "Prevalence", "median": "Median", "logistic": "Logistic (A)", "linear": "Linear (A)",
           "A": "Set A", "B": "Set B", "C": "Set C", "D": "Set D"}


def table(caption, label, columns, header, rows, wide=False):
    env = "table*" if wide else "table"
    body = [rf"\begin{{{env}}}[tb]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            r"\setlength{\tabcolsep}{4pt}",
            rf"\begin{{tabular}}{{{columns}}}", r"\toprule", header + r"\\", r"\midrule"]
    for row in rows:
        body.append(r"\midrule" if row is None else " & ".join(map(str, row)) + r"\\")
    body.extend([r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}"])
    return "\n".join(body)


def unified_tables():
    """All methods on the identical 2023 flights, from the post hoc family comparison."""
    tasks = json.loads((RESULTS / "families.json").read_text())["tasks"]
    names = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost"}

    def label(key, method):
        if ":" not in key:
            return METHODS[key]
        feature_set, family = key.split(":")
        return f"{names[family]}, set {feature_set}" + (r"$^{\dagger}$" if method["frozen_choice"] else "")

    def ordered(methods):
        keys = [k for k in ("prevalence", "median", "logistic", "linear") if k in methods]
        return keys + [f"{s}:{f}" for s in "CD" for f in names if f"{s}:{f}" in methods]

    rows = []
    for task in ("cancellation", "delay_15"):
        if rows:
            rows.append(None)
        rows.append([rf"\multicolumn{{7}}{{l}}{{{TASKS[task]}}}"])
        for key in ordered(tasks[task]["methods"]):
            m = tasks[task]["methods"][key]
            rows.append([label(key, m), f"{m['average_precision']:.3f}", f"{m['roc_auc']:.3f}",
                         "--" if m["precision"] is None else f"{m['precision']:.3f}",
                         f"{m['recall']:.3f}", f"{m['f1']:.3f}", f"{m['brier']:.4f}"])
    first = table("Unified comparison of classifiers on the identical 2023 holdout flights. Boosted models use the "
                  "frozen calibration and threshold rule; baselines use 0.5. $\\dagger$: the family frozen before "
                  "scoring; the other families were scored afterwards for this comparison.",
                  "tab:unified_class", "lrrrrrr", "Method & AP & AUC & Precision & Recall & F1 & Brier", rows, wide=True)
    methods = tasks["delay_minutes"]["methods"]
    rows = [[label(k, methods[k]), f"{methods[k]['mae_minutes']:.2f}", f"{methods[k]['rmse_minutes']:.2f}",
             f"{methods[k]['r2']:.3f}"] for k in ordered(methods)]
    second = table("Unified comparison of delay-minute regressors on the identical 2023 holdout flights.",
                   "tab:unified_reg", "lrrr", "Method & MAE & RMSE & $R^2$", rows)
    return first + "\n\n" + second


def generate():
    results = json.loads((RESULTS / "results.json").read_text())
    manifests = {key: json.loads((ROOT / "frozen" / name).read_text()) for key, name in FILES.items()}
    if not results["holdout_used"] or any(m["status"] != "frozen" for m in manifests.values()):
        raise ValueError("Expected the signed manifests and the 2023 results.")
    tasks = results["tasks"]
    sections = []

    rows = []
    for task in ("cancellation", "delay_15"):
        if rows:
            rows.append(None)
        entry = tasks[task]
        rows.append([rf"\multicolumn{{8}}{{l}}{{{TASKS[task]}, $n={entry['eligible']:,}$, "
                     rf"prevalence {100 * entry['positive'] / entry['eligible']:.2f}\%}}"])
        for key in ("prevalence", "logistic", "A", "B", "C", "D"):
            if key not in entry["methods"]:
                continue
            method = entry["methods"][key]
            m = method["at_threshold"]
            rows.append([METHODS[key], f"{m['average_precision']:.3f}", f"{m['roc_auc']:.3f}",
                         "--" if m["precision"] is None else f"{m['precision']:.3f}",
                         f"{m['recall']:.3f}", f"{m['f1']:.3f}", f"{m['brier']:.4f}",
                         f"{method['calibration_error']:.4f}"])
    sections.append(table(
        "Classifiers on the January--August 2023 holdout. Precision, recall and F1 use each model's frozen "
        "threshold; baselines use 0.5.", "tab:holdout_class", "lrrrrrrr",
        "Method & AP & AUC & Precision & Recall & F1 & Brier & ECE", rows, wide=True))

    entry = tasks["delay_minutes"]
    rows = [[METHODS[k], f"{v['mae_minutes']:.2f}", f"{v['rmse_minutes']:.2f}", f"{v['r2']:.3f}"]
            for k, v in ((k, entry["methods"][k]) for k in ("median", "linear", "A", "B", "C", "D"))]
    sections.append(table(f"Delay minutes on the 2023 holdout, $n={entry['eligible']:,}$.",
                          "tab:holdout_reg", "lrrr", "Method & MAE & RMSE & $R^2$", rows))

    rows = []
    for task, name in TASKS.items():
        metric = "MAE" if task == "delay_minutes" else "AP"
        for pair in ("B_minus_A", "C_minus_B", "D_minus_C"):
            diff = tasks[task]["differences"].get(pair)
            if diff:
                digits = 2 if metric == "MAE" else 3
                rows.append([name, metric, pair.replace("_minus_", r"$-$"), f"{diff['difference']:+.{digits}f}",
                             f"[{diff['ci_low']:+.{digits}f}, {diff['ci_high']:+.{digits}f}]"])
    sections.append(table("Ablation differences with 95\\% paired service-day bootstrap intervals (100 resamples).",
                          "tab:differences", "lllrr", "Task & Metric & Pair & Difference & Interval", rows))

    rows = []
    for key, manifest in manifests.items():
        for task, frozen in manifest["tasks"].items():
            classifier = "threshold" in frozen
            rows.append([key, TASKS[task], {"catboost": "CatBoost", "lightgbm": "LightGBM",
                                           "xgboost": "XGBoost"}[frozen["family"]],
                         frozen["scores_used"] if classifier else "--",
                         f"{frozen['threshold']:.3f}" if classifier else "--"])
    sections.append(table("Frozen choices, fixed before the holdout was read.", "tab:frozen", "lllll",
                          "Set & Task & Family & Scores & Threshold", rows))

    rows = []
    for task, keys in (("cancellation", ("C",)), ("delay_15", ("C", "D"))):
        for key in keys:
            counts = tasks[task]["methods"][key]["at_threshold"]["confusion_matrix"]
            rows.append([TASKS[task], key, *[f"{counts[k]:,}" for k in ("tn", "fp", "fn", "tp")]])
    sections.append(table("Holdout confusion counts at the frozen thresholds.", "tab:confusion",
                          "llrrrr", "Task & Set & TN & FP & FN & TP", rows))

    labels = {"no_delay": "0", "under_15": "$0<d<15$", "15_to_59": "$15\\leq d<60$", "60_plus": "$d\\geq60$"}
    by_set = {k: entry["methods"][k]["by_observed_delay"] for k in ("C", "D")}
    rows = [[label, f"{by_set['C'][key]['count']:,}",
             *[f"{by_set[k][key][m]:.1f}" for k in ("C", "D")
               for m in ("mae_minutes", "mean_signed_residual_minutes")]]
            for key, label in labels.items()]
    sections.append(table("Holdout regression error by observed delay (minutes). Residual is predicted minus actual.",
                          "tab:severity", "lrrrrr", "Actual & $n$ & C MAE & C res. & D MAE & D res.", rows))

    with (RESULTS / "slices.csv").open() as stream:
        slices = {(r["task"], r["slice"], r["group"], r["feature_set"]): r for r in csv.DictReader(stream)}
    rows = []
    for season, label in (("DJF", "Jan--Feb"), ("MAM", "Mar--May"), ("JJA", "Jun--Aug")):
        def value(task, key, column):
            return float(slices[(task, "season", season, key)][column])
        rows.append([label, f"{value('cancellation', 'C', 'average_precision'):.3f}",
                     f"{value('delay_15', 'C', 'average_precision'):.3f}",
                     f"{value('delay_15', 'D', 'average_precision'):.3f}",
                     f"{value('delay_minutes', 'C', 'mae_minutes'):.2f}",
                     f"{value('delay_minutes', 'D', 'mae_minutes'):.2f}"])
    sections.append(table("Holdout results by season: AP for classification, MAE (min) for delay minutes.",
                          "tab:season", "lrrrrr", "Months & Cancel C & Delay C & Delay D & MAE C & MAE D", rows))

    (PAPER / "tables" / "unified_tables.tex").write_text(
        "% Generated by generate_tables.py from reports/holdout-2023/families.json.\n" + unified_tables() + "\n")

    path = PAPER / "tables" / "holdout_tables.tex"
    path.write_text("% Generated by generate_tables.py from reports/holdout-2023 and frozen/.\n"
                    + "\n\n".join(sections) + "\n")


if __name__ == "__main__":
    generate()
