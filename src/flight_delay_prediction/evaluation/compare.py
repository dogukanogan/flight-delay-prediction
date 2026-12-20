"""Compare two saved prediction runs on identical flights, with a day-level bootstrap."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

FAMILIES = ("catboost", "lightgbm", "xgboost")
TASKS = {
    "cancellation": ("average_precision", "AP"),
    "delay_15": ("average_precision", "AP"),
    "delay_minutes": ("mae_minutes", "MAE"),
}
SELECTION_END = pd.Timestamp("2022-06-30")


def _metric(kind: str, y, values) -> float:
    if kind == "AP":
        return float(average_precision_score(y, values))
    return float(np.abs(values - y).mean())


def compare_runs(run_a: Path, run_b: Path, output: Path, bootstrap: int = 100, seed: int = 42) -> dict:
    """Score run B against run A on the same flights and windows.

    The difference is B minus A. Higher is better for AP and lower for MAE. The
    confidence interval resamples whole service days, because flights on one day
    share weather and operations. It is computed only for the window that played
    no part in choosing settings.
    """
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new output directory.")
    rng = np.random.default_rng(seed)
    rows = []
    for task, (_, kind) in TASKS.items():
        a = pq.read_table(run_a / f"validation_predictions_{task}.parquet").to_pandas()
        b = pq.read_table(run_b / f"validation_predictions_{task}.parquet").to_pandas()
        if not (a["flight_id"].equals(b["flight_id"]) and np.array_equal(a["y_true"], b["y_true"])):
            raise ValueError(f"{task}: the two runs do not score the same flights.")
        days = pd.to_datetime(a["service_date"])
        selection = (days <= SELECTION_END).to_numpy()
        y = a["y_true"].to_numpy(dtype=float)
        for window, mask in (("selection_2022_jan_jun", selection), ("aside_2022_jul_dec", ~selection)):
            window_days = days[mask].dt.normalize().to_numpy()
            positions = np.flatnonzero(mask)
            groups = pd.Series(positions).groupby(window_days).apply(np.asarray).tolist()
            for family in FAMILIES:
                va, vb = a[family].to_numpy(float), b[family].to_numpy(float)
                score_a, score_b = _metric(kind, y[mask], va[mask]), _metric(kind, y[mask], vb[mask])
                row = {
                    "task": task, "family": family, "window": window, "metric": kind,
                    "flights": int(mask.sum()), "days": len(groups),
                    "a": score_a, "b": score_b, "difference": score_b - score_a,
                }
                if window == "aside_2022_jul_dec" and bootstrap > 0:
                    diffs = []
                    for _ in range(bootstrap):
                        draw = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                        diffs.append(_metric(kind, y[draw], vb[draw]) - _metric(kind, y[draw], va[draw]))
                    row["ci_low"], row["ci_high"] = (float(q) for q in np.percentile(diffs, [2.5, 97.5]))
                    row["bootstrap_resamples"] = bootstrap
                rows.append(row)
    result = {
        "run_a": run_a.name, "run_b": run_b.name,
        "feature_set_a": json.loads((run_a / "metrics.json").read_text())["feature_set"],
        "feature_set_b": json.loads((run_b / "metrics.json").read_text())["feature_set"],
        "difference": "B minus A. Higher is better for AP, lower is better for MAE.",
        "interval": "95% percentile interval over service-day bootstrap, aside window only",
        "seed": seed, "rows": rows,
    }
    output.mkdir(parents=True)
    (output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
