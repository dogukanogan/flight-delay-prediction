"""Classification and regression metrics with explicit unavailable values."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, r2_score, roc_auc_score

# Observed nonnegative delay in minutes: zero, then half-open ranges [low, high).
SEVERITY_BINS = (
    ("no_delay", 0.0, np.nextafter(0.0, 1.0)),
    ("under_15", np.nextafter(0.0, 1.0), 15.0),
    ("15_to_59", 15.0, 60.0),
    ("60_plus", 60.0, float("inf")),
)


def classification_metrics(y_true, scores, threshold: float | None = None) -> dict:
    """Return count, prevalence, AP, ROC-AUC, and Brier. Use None when undefined.

    With a threshold, add precision, recall, F1, and the confusion matrix.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    result = {
        "eligible_count": int(y.size),
        "positive_count": positives,
        "positive_prevalence": positives / y.size if y.size else None,
    }
    both = 0 < positives < y.size
    result["average_precision"] = float(average_precision_score(y, p)) if both else None
    result["roc_auc"] = float(roc_auc_score(y, p)) if both else None
    result["brier"] = float(brier_score_loss(y, p)) if y.size else None
    if threshold is not None:
        predicted = p >= threshold
        tp = int((predicted & (y == 1)).sum())
        fp = int((predicted & (y == 0)).sum())
        fn = int((~predicted & (y == 1)).sum())
        tn = int((~predicted & (y == 0)).sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
        result.update(
            threshold=threshold, precision=precision, recall=recall, f1=f1,
            confusion_matrix={"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        )
    return result


def regression_metrics(y_true, predictions) -> dict:
    """Return MAE, RMSE, R², and MAE with signed residuals by observed severity."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(predictions, dtype=float)
    residual = p - y
    result = {
        "eligible_count": int(y.size),
        "mae_minutes": float(np.abs(residual).mean()) if y.size else None,
        "rmse_minutes": float(np.sqrt((residual ** 2).mean())) if y.size else None,
        "r2": float(r2_score(y, p)) if y.size > 1 and y.var() > 0 else None,
        "by_observed_delay": {},
    }
    for name, low, high in SEVERITY_BINS:
        mask = (y >= low) & (y < high)
        count = int(mask.sum())
        result["by_observed_delay"][name] = {
            "count": count,
            "mae_minutes": float(np.abs(residual[mask]).mean()) if count else None,
            "mean_signed_residual_minutes": float(residual[mask].mean()) if count else None,
        }
    return result
