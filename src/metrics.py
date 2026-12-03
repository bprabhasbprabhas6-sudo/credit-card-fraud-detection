"""Binary classification metrics and threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary(
    y_true: np.ndarray | list[int],
    scores: np.ndarray | list[float],
    threshold: float,
) -> dict[str, Any]:
    """Evaluate risk scores at a decision threshold."""

    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    predictions = (values >= threshold).astype(int)

    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(truth, predictions)),
        "precision": float(precision_score(truth, predictions, zero_division=0)),
        "recall": float(recall_score(truth, predictions, zero_division=0)),
        "f1": float(f1_score(truth, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, values)),
        "pr_auc": float(average_precision_score(truth, values)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "alerts": int(predictions.sum()),
        "alert_rate": float(predictions.mean()),
        "fraud_count": int(truth.sum()),
        "transaction_count": int(len(truth)),
    }


def select_threshold(
    y_true: np.ndarray | list[int],
    scores: np.ndarray | list[float],
    *,
    min_threshold: float = 0.02,
    max_threshold: float = 0.98,
) -> tuple[float, dict[str, Any]]:
    """Choose the F1-maximising threshold on validation data.

    A small grid is used rather than every unique score so the selected
    threshold is easier to explain in the dashboard.
    """

    truth = np.asarray(y_true, dtype=int)
    values = np.asarray(scores, dtype=float)
    candidates = np.round(np.arange(min_threshold, max_threshold + 0.001, 0.005), 4)

    predictions = values[None, :] >= candidates[:, None]
    true_positives = (predictions & (truth == 1)).sum(axis=1)
    false_positives = (predictions & (truth == 0)).sum(axis=1)
    false_negatives = (~predictions & (truth == 1)).sum(axis=1)

    precision = true_positives / np.maximum(true_positives + false_positives, 1)
    recall = true_positives / np.maximum(true_positives + false_negatives, 1)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1e-12)

    # Maximise F1, then recall, then minimise false positives.
    order = np.lexsort((-false_positives, recall, f1))
    best_index = int(order[-1])
    best_threshold = float(candidates[best_index])
    return best_threshold, evaluate_binary(truth, values, best_threshold)
