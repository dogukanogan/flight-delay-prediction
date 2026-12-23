"""Plot documented LightGBM ablation aggregates, without accessing predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parent


def main():
    # Transcribed from docs/FEATURE_SET_COMPARISON.md and SET_C_FEATURES.md,
    # matched raw-score July--December 2022 validation (squared-error minutes).
    sets = ["A", "B", "C"]
    fig, (ap, mae) = plt.subplots(2, 1, figsize=(3.45, 3.55), layout="constrained")
    ap.plot(sets, [.0328, .1268, .3695], "o-", color="#176c97", label="Cancellation")
    ap.plot(sets, [.3481, .3963, .4586], "s-", color="#ad5324", label="Delay ≥15 min")
    ap.axhline(.0216, color="#176c97", linestyle=":", linewidth=.9)
    ap.axhline(.2090, color="#ad5324", linestyle=":", linewidth=.9)
    ap.set_ylim(0, .52)
    ap.set_ylabel("Average precision", fontsize=8)
    ap.legend(fontsize=7, loc="upper left")
    ap.set_title("LightGBM · July–December 2022 validation", fontsize=8.5)
    mae.plot(sets, [19.10, 18.55, 19.04], "o-", color="#247c89", label="Squared error")
    mae.axhline(15.05, color="#555555", linestyle="--", linewidth=1, label="Training median")
    mae.set_ylim(14, 20)
    mae.set_ylabel("MAE (minutes)", fontsize=8)
    mae.set_xlabel("Feature set", fontsize=8)
    mae.legend(fontsize=7, loc="lower right")
    for axis in (ap, mae):
        axis.tick_params(labelsize=8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    fig.savefig(PAPER / "figures" / "validation_ablation.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
