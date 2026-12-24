"""Print-sized validation panels. Colors are supplemented by labels and markers."""

import numpy as np
from matplotlib.figure import Figure
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from ..evaluation.compare import TASKS
from ..evaluation.holdout import CALIBRATION_BINS, FEATURE_SETS, LOW_SAMPLE
from ..models.boosted import FAMILIES

INK, BLUE, TEAL, GOLD, MUTED = "#152f49", "#2364ab", "#007e78", "#b35416", "#526880"
COLORS = [BLUE, GOLD, TEAL]
TITLES = {"cancellation": "Cancellation risk", "delay_15": "Departure delay ≥15 min if operated",
          "delay_minutes": "Departure delay minutes if operated"}


def fmt(value):
    return "N/A" if value is None else f"{value:.3f}"


def page(title, note, synthetic, height=5.7, *, holdout=False):
    fig = Figure(figsize=(7.16, height))
    fig.text(.02, 1 - .16 / height, "SYNTHETIC FIXTURE   /   NOT STUDY RESULTS" if synthetic else
             "ARCHIVED HOLDOUT   /   2023" if holdout else "DEVELOPMENT   /   VALIDATION ONLY", size=8, weight="bold", color=GOLD, va="top")
    fig.text(.98, 1 - .16 / height, "JAN – AUG 2023" if holdout else "JUL – DEC 2022", size=8, ha="right", color=MUTED, va="top")
    fig.text(.02, 1 - .36 / height, title, size=11.5 if len(title) > 48 else 13, weight="bold", color=INK, va="top")
    fig.text(.02, 1 - .63 / height, note, size=8, color=INK, va="top")
    return fig


def finish(fig):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e9ef", linewidth=.55)
    fig.tight_layout(rect=(0, .03, 1, 1 - .82 / fig.get_figheight()), h_pad=1.5, w_pad=1.6)
    return fig


def unavailable(ax, text):
    ax.set_axis_off()
    ax.text(.5, .5, text, ha="center", va="center", color=MUTED, transform=ax.transAxes)


def classification(task, frame, scores, info, synthetic):
    m = info["metrics"]
    prevalence = m["positive_prevalence"]
    fig = page(TITLES[task] + "   /   " + info["label"],
               f"AP {fmt(m['average_precision'])}     ROC-AUC {fmt(m['roc_auc'])}     Brier {fmt(m['brier'])}"
               f"     n = {len(frame):,}     Positive = {m['positive_count']:,} ({prevalence:.2%})", synthetic, 6.45, holdout=info.get("holdout", False))
    (pr, roc), (cm, cal) = fig.subplots(2, 2)
    pr.set_title("Precision–recall")
    roc.set_title("ROC")
    if m["average_precision"] is None:
        for ax in (pr, roc):
            unavailable(ax, "Unavailable · single class")
    else:
        precision, recall, _ = precision_recall_curve(frame.y_true, scores)
        pr.step(recall, precision, where="post", rasterized=len(recall) > 20000, color=TEAL, lw=1.6, label=f"AP {fmt(m['average_precision'])}")
        pr.axhline(prevalence, color=GOLD, ls="--", label=f"Prevalence {prevalence:.2%}")
        pr.set(xlabel="Recall", ylabel="Precision")
        pr.legend()
        fpr, tpr, _ = roc_curve(frame.y_true, scores)
        roc.plot([0, 1], [0, 1], "--", color=MUTED, lw=1)
        roc.plot(fpr, tpr, rasterized=len(fpr) > 20000, color=BLUE, lw=1.5)
        roc.set(xlabel="False positive rate", ylabel="True positive rate")
        for ax in (pr, roc):
            ax.set(xlim=(0, 1), ylim=(-.015, 1.02))
    if "threshold" not in m:
        unavailable(cm, "Confusion matrix unavailable\nNo saved decision threshold")
    else:
        counts = m["confusion_matrix"]
        matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
        cm.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
        for (i, j), count in np.ndenumerate(matrix):
            cm.text(j, i, f"{count:,}", ha="center", va="center", weight="bold",
                    color="white" if count > .55 * matrix.max() else INK)
        cm.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["No", "Yes"], yticklabels=["No", "Yes"],
               ylabel="Observed", xlabel="Predicted")
        cm.set_title(info["decision"] if "decision" in info else f"Saved threshold ≥ {m['threshold']:.4f}")
    extent = .05
    for name, color, marker in (("raw", BLUE, "o"), ("calibrated", GOLD, "s"), ("archived", TEAL, "o")):
        if name not in info["probabilities"]:
            continue
        observed, predicted = calibration_curve(frame.y_true, frame[name], n_bins=CALIBRATION_BINS,
                                                strategy="quantile")
        extent = max(extent, predicted.max(), observed.max())
        cal.plot(predicted, observed, marker=marker, color=color, ms=4,
                 label=f"{name.capitalize()} · Brier {fmt(info['probabilities'][name]['brier'])}")
    extent = min(1., extent * 1.1)
    cal.plot([0, extent], [0, extent], ls="--", color=MUTED, lw=1, zorder=0)
    cal.set(title="Reliability · quantile bins", xlabel="Mean predicted probability", ylabel="Observed rate")
    cal.legend(loc="best")
    footer = (f"Precision {fmt(m['precision'])}     Recall {fmt(m['recall'])}     F1 {fmt(m['f1'])}"
              if "threshold" in m else "Decision metrics unavailable")
    fig.text(.02, .018, footer + ("     •     Decisions frozen before scoring." if info.get("holdout") else
                                     "     •     Calibration and threshold selection overlap this window."), size=7.5)
    finish(fig)
    cm.grid(False)
    return fig


def regression(frame, scores, info, synthetic):
    m = info["metrics"]
    fig = page(TITLES["delay_minutes"] + "   /   " + info["label"],
               f"MAE {m['mae_minutes']:.2f} min     RMSE {m['rmse_minutes']:.2f} min     "
               f"R² {fmt(m['r2'])}     n = {len(scores):,}", synthetic, 6.25, holdout=info.get("holdout", False))
    (actual, hist), (scatter, severity) = fig.subplots(2, 2)
    y = frame.y_true.to_numpy(float)
    residual = scores - y
    for ax, x, z in ((actual, y, scores), (scatter, scores, residual)):
        ax.hexbin(x, z, gridsize=40, mincnt=1, bins="log", cmap="viridis", rasterized=True)
    limit = max(y.max(), scores.max(), 1)
    actual.plot([0, limit], [0, limit], "--", lw=1, color=GOLD)
    actual.set(title="Observed vs predicted", xlabel="Observed (min)", ylabel="Predicted (min)")
    hist.hist(residual, bins=45, color=TEAL)
    hist.axvline(0, ls="--", color=GOLD)
    hist.set(title="Signed error", xlabel="Predicted − observed (min)", ylabel="Flights")
    scatter.set(title="Residual vs prediction", xlabel="Predicted (min)", ylabel="Residual (min)")
    scatter.axhline(0, ls="--", color=GOLD, lw=1)
    severity.set(title="MAE by observed severity", xlabel="MAE (min)")
    groups = list(m["by_observed_delay"].values())
    labels = ["0", "(0, 15)", "[15, 60)", "≥60"]
    for i, row in enumerate(groups):
        value = row["mae_minutes"]
        severity.barh(i, value or 0, color=BLUE)
        severity.annotate("N/A" if value is None else f"{value:.1f}", (value or 0, i),
                          xytext=(3, 0), textcoords="offset points", va="center")
    severity.set_yticks(range(4), [f"{k} min · {v['count']:,}" for k, v in zip(labels, groups)])
    severity.invert_yaxis()
    severity.margins(x=.32)
    fig.text(.02, .018, "Hexagons show log flight counts (purple to yellow). Severity labels include flight counts.", size=8)
    return finish(fig)


def comparison(task, info, synthetic):
    key, unit = TASKS[task]
    data = info["comparisons"]
    rows = [(k.replace("_", " ").title(), v[key], MUTED) for k, v in data["baselines"].items()]
    if not rows:
        rows.append(("Baselines", None, MUTED))
    for i, feature in enumerate(FEATURE_SETS):
        chosen = data["selected"].get(feature)
        if chosen:
            mode = "" if unit == "MAE" else f" · {chosen['column']}"
            rows.append((f"{feature} / {chosen['family']}{mode} †", chosen[key], COLORS[i]))
        raw = data["raw"].get(feature, {})
        for family in FAMILIES:
            if family in raw:
                rows.append((f"{feature} / {family}", raw[family][key], COLORS[i]))
        if not raw and not chosen:
            rows.append((f"Set {feature}", None, MUTED))
    fig = page(TITLES[task] + "   /   Matched models",
               f"Same {info['metrics']['eligible_count']:,} eligible flights   •   "
               + ("AP · higher is better" if unit == "AP" else "MAE in minutes · lower is better"), synthetic,
               max(4.6, 2 + .28 * len(rows)))
    ax = fig.subplots()
    for i, (_, value, color) in enumerate(rows):
        ax.barh(i, value or 0, height=.6, color=color)
        ax.annotate(fmt(value) if value is not None else "Unavailable", (value or 0, i),
                    xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.margins(x=.2)
    ax.set_xlabel("Average precision" if unit == "AP" else "Mean absolute error (min)")
    fig.text(.02, .015, "† Selected run. Other boosted rows use raw predictions. Set D excluded by protocol.", size=8)
    return finish(fig)


def subgroup(task, info, synthetic):
    key, unit = TASKS[task]
    groups = info["groups"]
    fig = page(TITLES[task] + "   /   Validation groups",
               f"{info['label']}    •    {unit} " + ("and observed prevalence" if unit == "AP" else "in minutes"),
               synthetic, 1.95 + .218 * len(groups))
    ax = fig.subplots()
    labels = []
    for i, row in enumerate(groups):
        label = row["label"]
        n, p = row["eligible_count"], row.get("positive_prevalence")
        text = f"{row['group']} / {label}   n={n:,}" if row["metadata_available"] else f"Weather / {label} · unavailable"
        if p is not None:
            text += f"   {p:.2%}"
        labels.append(text + (" *" if n and row["low_sample"] else ""))
        if row[key] is None:
            ax.text(.008, i, "N/A", transform=ax.get_yaxis_transform(), va="center", color=MUTED)
        else:
            ax.plot(row[key], i, "o", color=GOLD if row["low_sample"] else TEAL, ms=5)
            ax.annotate(fmt(row[key]), (row[key], i), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .4, -.6)
    ax.set_xlim(0, max([r[key] or 0 for r in groups] + [.01]) * 1.27)
    ax.set_xlabel("Average precision" if unit == "AP" else "MAE (min)")
    limit = "positive flights" if unit == "AP" else "flights"
    fig.text(.02, .018, f"* Fewer than {LOW_SAMPLE} {limit}. Descriptive only. N/A indicates empty or undefined.", size=8)
    return finish(fig)


def paired(task, info, synthetic):
    rows = info["intervals"]
    fig = page(TITLES[task] + "   /   Feature gains",
               "Raw models   •   95% paired service-day bootstrap intervals   •   second set minus first",
               synthetic, max(3.5, 1.8 + .4 * len(rows)))
    ax = fig.subplots()
    ax.axvline(0, ls="--", color=MUTED)
    for i, row in enumerate(rows):
        ax.hlines(i, row["ci_low"], row["ci_high"], color=TEAL, lw=2)
        ax.plot(row["difference"], i, "o", color=INK)
    ax.set_yticks(range(len(rows)), [r["pair"] + "   " + r["family"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Δ MAE (min) · lower is better" if task == "delay_minutes" else "Δ AP · higher is better")
    return finish(fig)


def learning(tasks, synthetic):
    fig = page("Learning curves   /   Fixed model settings",
               "Nested training subsets   •   Raw validation scores   •   No retuning or recalibration", synthetic, 4)
    for ax, (task, info) in zip(fig.subplots(1, 3), tasks.items()):
        points = info["learning"]
        ax.plot([r["size"] for r in points], [r["score"] for r in points], "o-", color=TEAL)
        label = {"cancellation": "Cancellation", "delay_15": "Delay ≥15 min", "delay_minutes": "Delay minutes"}[task]
        ax.set(title=f"{label}\n{info['policy']['family']}", xlabel="Training flights",
               ylabel="MAE (min)" if task == "delay_minutes" else "Average precision")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 5))
    return finish(fig)
