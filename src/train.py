"""Train the supervised + anomaly-detection fraud model.

Example
-------
    py -3 -m src.train --data data/creditcard.csv
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression

from src.config import (
    ARTIFACT_DIR,
    DATA_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    RISK_WEIGHTS,
    SAMPLE_TRANSACTIONS_PATH,
    TARGET_COLUMN,
    TEST_SCORES_PATH,
)
from src.data import load_dataset, select_sample_transactions, split_dataset
from src.features import (
    build_preprocessor,
    legitimate_statistics,
    prepare_features,
)
from src.metrics import evaluate_binary, select_threshold
from src.scoring import (
    blend_risk_scores,
    normalise_anomaly_scores,
    positive_class_probability,
    risk_tier,
    score_transactions,
)

MODEL_NAMES = {
    "hgb": "HistGradientBoostingClassifier",
    "logreg": "LogisticRegression",
    "rf": "RandomForestClassifier",
}


def build_classifier(name: str, *, fast: bool, random_state: int) -> Any:
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=120 if fast else 300,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=random_state,
            verbose=0,
        )
    if name == "logreg":
        return LogisticRegression(
            max_iter=2_000,
            class_weight="balanced",
            solver="liblinear",
            random_state=random_state,
        )
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=150 if fast else 300,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_anomaly_model(
    transformed_train: np.ndarray,
    y_train: np.ndarray,
    *,
    fast: bool,
    random_state: int,
) -> tuple[IsolationForest, dict[str, float]]:
    legitimate = transformed_train[y_train == 0]
    if len(legitimate) < 50:
        legitimate = transformed_train

    anomaly_model = IsolationForest(
        n_estimators=100 if fast else 200,
        max_samples="auto",
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    )
    anomaly_model.fit(legitimate)

    raw_scores = -anomaly_model.score_samples(legitimate)
    low, high = np.quantile(raw_scores, [0.01, 0.995])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(raw_scores))
        high = float(np.max(raw_scores))
    if high <= low:
        high = low + 1e-9

    return anomaly_model, {"low": float(low), "high": float(high)}


def build_risk_scores(
    probabilities: np.ndarray,
    raw_anomaly_scores: np.ndarray,
    anomaly_norm: dict[str, float],
    weights: dict[str, float],
) -> np.ndarray:
    anomaly_scores = normalise_anomaly_scores(raw_anomaly_scores, anomaly_norm)
    return blend_risk_scores(probabilities, anomaly_scores, weights)


def save_artifacts(
    *,
    artifacts: Path,
    bundle: dict[str, Any],
    metrics: dict[str, Any],
    test_scores: pd.DataFrame,
    samples: pd.DataFrame,
) -> None:
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifacts / MODEL_PATH.name, compress=3)

    with (artifacts / METRICS_PATH.name).open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    test_scores.to_csv(artifacts / TEST_SCORES_PATH.name, index=False)
    samples.to_csv(artifacts / SAMPLE_TRANSACTIONS_PATH.name, index=False)


def print_metrics(label: str, metrics: dict[str, Any]) -> None:
    print(
        f"{label}: precision={metrics['precision']:.3f} "
        f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} "
        f"PR-AUC={metrics['pr_auc']:.3f} ROC-AUC={metrics['roc_auc']:.3f} "
        f"alerts={metrics['alerts']:,}"
    )


def train(args: argparse.Namespace) -> None:
    started_at = time.perf_counter()
    trained_at = datetime.now(timezone.utc).isoformat()

    print(f"Loading dataset: {args.data}")
    frame, dataset_summary = load_dataset(args.data)
    print(
        f"Loaded {dataset_summary['rows']:,} unique transactions "
        f"({dataset_summary['fraud_count']:,} fraud, "
        f"{dataset_summary['fraud_rate']:.3%})."
    )

    train_frame, validation_frame, test_frame = split_dataset(
        frame,
        test_size=args.test_size,
        validation_size=args.validation_size,
        random_state=args.random_state,
    )
    print(
        f"Split sizes: train={len(train_frame):,} "
        f"validation={len(validation_frame):,} test={len(test_frame):,}"
    )

    y_train = train_frame[TARGET_COLUMN].to_numpy(dtype=int)
    y_validation = validation_frame[TARGET_COLUMN].to_numpy(dtype=int)
    y_test = test_frame[TARGET_COLUMN].to_numpy(dtype=int)

    preprocessor = build_preprocessor()
    print("Fitting preprocessing pipeline...")
    transformed_train = preprocessor.fit_transform(prepare_features(train_frame))
    transformed_validation = preprocessor.transform(
        prepare_features(validation_frame)
    )
    transformed_test = preprocessor.transform(prepare_features(test_frame))

    print(f"Training {MODEL_NAMES[args.model]}...")
    classifier = build_classifier(
        args.model, fast=args.fast, random_state=args.random_state
    )
    classifier.fit(transformed_train, y_train)

    print("Fitting isolation forest on legitimate transactions...")
    anomaly_model, anomaly_norm = fit_anomaly_model(
        transformed_train,
        y_train,
        fast=args.fast,
        random_state=args.random_state,
    )

    validation_probabilities = positive_class_probability(
        classifier, transformed_validation
    )
    validation_raw_anomaly = -anomaly_model.score_samples(transformed_validation)
    validation_risk = build_risk_scores(
        validation_probabilities,
        validation_raw_anomaly,
        anomaly_norm,
        RISK_WEIGHTS,
    )

    threshold, validation_metrics = select_threshold(
        y_validation, validation_risk, min_threshold=2.0, max_threshold=98.0
    )
    print(f"Selected risk threshold: {threshold:.1f}/100")
    print_metrics("Validation", validation_metrics)

    test_probabilities = positive_class_probability(classifier, transformed_test)
    test_raw_anomaly = -anomaly_model.score_samples(transformed_test)
    test_anomaly_scores = normalise_anomaly_scores(test_raw_anomaly, anomaly_norm)
    test_risk = blend_risk_scores(test_probabilities, test_anomaly_scores, RISK_WEIGHTS)

    test_metrics = evaluate_binary(y_test, test_risk, threshold)
    supervised_metrics = evaluate_binary(y_test, test_probabilities, 0.5)
    print_metrics("Test (hybrid)", test_metrics)
    print_metrics("Test (supervised at 0.5)", supervised_metrics)

    test_scores = test_frame.loc[:, ["Time", "Amount", TARGET_COLUMN]].copy()
    test_scores["p_fraud"] = test_probabilities
    test_scores["anomaly_score"] = test_anomaly_scores
    test_scores["risk_score"] = test_risk
    test_scores["flagged"] = test_risk >= threshold
    test_scores["risk_tier"] = risk_tier(test_scores["risk_score"])

    samples = select_sample_transactions(
        test_frame, per_class=args.sample_per_class, random_state=args.random_state
    )

    training_seconds = time.perf_counter() - started_at
    metrics = {
        "model_name": MODEL_NAMES[args.model],
        "model_key": args.model,
        "trained_at": trained_at,
        "training_seconds": training_seconds,
        "risk": {
            "threshold": threshold,
            "threshold_percent": threshold,
            "weights": RISK_WEIGHTS,
        },
        "dataset": dataset_summary,
        "split": {
            "train": int(len(train_frame)),
            "validation": int(len(validation_frame)),
            "test": int(len(test_frame)),
        },
        "evaluation": {
            "validation": {"hybrid": validation_metrics},
            "test": {
                "hybrid": test_metrics,
                "supervised_at_0_5": supervised_metrics,
            },
        },
        "anomaly_norm": anomaly_norm,
        "feature_columns": FEATURE_COLUMNS,
    }

    bundle = {
        "version": 1,
        "model_name": MODEL_NAMES[args.model],
        "trained_at": trained_at,
        "preprocessor": preprocessor,
        "classifier": classifier,
        "anomaly_model": anomaly_model,
        "anomaly_norm": anomaly_norm,
        "risk_weights": RISK_WEIGHTS,
        "risk_threshold": threshold,
        "feature_columns": FEATURE_COLUMNS,
        "training_stats": legitimate_statistics(train_frame, train_frame[TARGET_COLUMN]),
        "metrics": metrics,
    }

    artifacts = Path(args.artifacts)
    save_artifacts(
        artifacts=artifacts,
        bundle=bundle,
        metrics=metrics,
        test_scores=test_scores,
        samples=samples,
    )
    print(f"Saved model and metrics to {artifacts.resolve()}")

    # Smoke-check the exact scoring path the dashboard uses.
    sample_scores = score_transactions(bundle, test_frame.head(5))
    print(
        "Scoring smoke check:",
        ", ".join(f"{value:.1f}" for value in sample_scores["risk_score"]),
    )
    print(f"Finished in {training_seconds:.1f}s.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a credit-card fraud detection model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_PATH,
        help="Path to creditcard.csv.",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=ARTIFACT_DIR,
        help="Directory where model artifacts are written.",
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_NAMES),
        default="hgb",
        help="Supervised classifier to train.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.15,
        help="Fraction of transactions reserved for the final test set.",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.15,
        help="Fraction of the full dataset reserved for threshold selection.",
    )
    parser.add_argument(
        "--sample-per-class",
        type=int,
        default=8,
        help="Labelled examples per class saved for the dashboard picker.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Reduce estimators for a quicker demo or smoke test.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
