"""Load a trained model bundle and score transactions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, RISK_BANDS
from src.features import prepare_features


def load_bundle(path: str | Path = MODEL_PATH) -> dict[str, Any] | None:
    """Load the serialized model bundle, or return ``None`` when it is absent."""

    model_path = Path(path)
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def positive_class_probability(
    classifier: Any, transformed: np.ndarray
) -> np.ndarray:
    probabilities = classifier.predict_proba(transformed)
    classes = list(getattr(classifier, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
    return np.asarray(probabilities[:, positive_index], dtype=float)


def risk_tier(score: float | pd.Series) -> str | pd.Series:
    """Map a 0-100 risk score to a human-readable band."""

    if isinstance(score, pd.Series):
        return pd.Series(
            [risk_tier(float(value)) for value in score], index=score.index
        )

    for lower, upper, label in RISK_BANDS:
        if lower <= score < upper:
            return label
    return "Critical"


def normalise_anomaly_scores(
    raw_scores: np.ndarray | list[float],
    anomaly_norm: dict[str, float],
) -> np.ndarray:
    """Map raw isolation-forest scores to the 0-1 range using train quantiles."""

    anomaly_low = float(anomaly_norm["low"])
    anomaly_high = float(anomaly_norm["high"])
    span = max(anomaly_high - anomaly_low, 1e-9)
    return np.clip(
        (np.asarray(raw_scores, dtype=float) - anomaly_low) / span, 0.0, 1.0
    )


def blend_risk_scores(
    probabilities: np.ndarray | list[float],
    anomaly_scores: np.ndarray | list[float],
    weights: dict[str, float],
) -> np.ndarray:
    """Blend supervised fraud probability and unsupervised anomaly score."""

    supervised_weight = float(weights.get("supervised", 0.8))
    anomaly_weight = float(weights.get("anomaly", 0.2))
    weight_total = max(supervised_weight + anomaly_weight, 1e-9)
    supervised_weight /= weight_total
    anomaly_weight /= weight_total

    risk_scores = 100.0 * (
        supervised_weight * np.asarray(probabilities, dtype=float)
        + anomaly_weight * np.asarray(anomaly_scores, dtype=float)
    )
    return np.clip(risk_scores, 0.0, 100.0)


def score_transactions(
    bundle: dict[str, Any], frame: pd.DataFrame, *, threshold: float | None = None
) -> pd.DataFrame:
    """Score a batch of transactions and return probabilities and risk bands.

    ``threshold`` is expressed on the same 0-100 scale as ``risk_score``.
    """

    features = prepare_features(frame)
    transformed = bundle["preprocessor"].transform(features)
    probabilities = positive_class_probability(bundle["classifier"], transformed)

    anomaly_raw = -bundle["anomaly_model"].score_samples(transformed)
    anomaly_scores = normalise_anomaly_scores(anomaly_raw, bundle["anomaly_norm"])
    risk_scores = blend_risk_scores(
        probabilities, anomaly_scores, bundle.get("risk_weights", {})
    )

    decision_threshold = float(
        threshold if threshold is not None else bundle.get("risk_threshold", 50.0)
    )

    result = pd.DataFrame(
        {
            "p_fraud": probabilities,
            "anomaly_score": anomaly_scores,
            "risk_score": risk_scores,
        },
        index=frame.index,
    )
    result["flagged"] = result["risk_score"] >= decision_threshold
    result["risk_tier"] = risk_tier(result["risk_score"])
    return result


def score_transaction(
    bundle: dict[str, Any],
    transaction: pd.Series | dict[str, Any],
    *,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Score a single transaction and return a plain dictionary."""

    row = pd.DataFrame([dict(transaction)])
    scored = score_transactions(bundle, row, threshold=threshold).iloc[0]
    return {
        "p_fraud": float(scored["p_fraud"]),
        "anomaly_score": float(scored["anomaly_score"]),
        "risk_score": float(scored["risk_score"]),
        "flagged": bool(scored["flagged"]),
        "risk_tier": str(scored["risk_tier"]),
    }
