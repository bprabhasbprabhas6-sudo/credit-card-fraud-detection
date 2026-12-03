"""Pure-logic tests that do not need the Kaggle dataset or trained artifacts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURE_COLUMNS, RAW_FEATURES, TARGET_COLUMN, V_COLUMNS
from src.data import split_dataset
from src.features import prepare_features, validate_transaction_columns
from src.metrics import evaluate_binary, select_threshold
from src.scoring import blend_risk_scores, normalise_anomaly_scores, risk_tier


def make_transactions(rows: int = 5, *, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, len(V_COLUMNS))), columns=V_COLUMNS)
    frame.insert(0, "Time", np.arange(rows, dtype=float) * 3_600.0)
    frame["Amount"] = rng.uniform(1.0, 500.0, size=rows)
    return frame


def test_prepare_features_adds_cyclical_time() -> None:
    prepared = prepare_features(make_transactions())

    assert list(prepared.columns) == FEATURE_COLUMNS
    assert prepared["hour_sin"].between(-1.0, 1.0).all()
    assert prepared["hour_cos"].between(-1.0, 1.0).all()
    # One hour after midnight should sit near sin=sin(15deg), cos=cos(15deg).
    assert prepared.loc[1, "hour_sin"] == pytest.approx(np.sin(np.pi / 12), abs=1e-9)
    assert prepared.loc[1, "hour_cos"] == pytest.approx(np.cos(np.pi / 12), abs=1e-9)


def test_prepare_features_rejects_missing_columns() -> None:
    incomplete = make_transactions().drop(columns=["V3"])

    with pytest.raises(ValueError, match="V3"):
        validate_transaction_columns(incomplete)
    with pytest.raises(ValueError, match="V3"):
        prepare_features(incomplete)


def test_select_threshold_maximises_f1_on_100_point_scale() -> None:
    truth = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([5.0, 20.0, 60.0, 70.0, 90.0, 95.0])

    threshold, metrics = select_threshold(
        truth, scores, min_threshold=2.0, max_threshold=98.0
    )

    assert threshold == 70.0
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_evaluate_binary_confusion_counts() -> None:
    metrics = evaluate_binary(
        [0, 0, 1, 1], [10.0, 80.0, 20.0, 90.0], threshold=50.0
    )

    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 1
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]


def test_blend_risk_scores_normalises_weights_and_clips() -> None:
    blended = blend_risk_scores(
        [0.0, 0.5, 1.0],
        [0.0, 0.5, 1.0],
        {"supervised": 3.0, "anomaly": 1.0},
    )

    assert blended.tolist() == pytest.approx([0.0, 50.0, 100.0])


def test_anomaly_normalisation_clips_to_unit_range() -> None:
    normalised = normalise_anomaly_scores(
        [-1.0, 0.5, 2.0], {"low": 0.0, "high": 1.0}
    )

    assert normalised.tolist() == pytest.approx([0.0, 0.5, 1.0])


def test_risk_tiers_cover_boundaries() -> None:
    assert risk_tier(0.0) == "Low"
    assert risk_tier(29.99) == "Low"
    assert risk_tier(30.0) == "Medium"
    assert risk_tier(60.0) == "High"
    assert risk_tier(85.0) == "Critical"
    assert risk_tier(100.0) == "Critical"


def test_split_dataset_is_stratified_and_disjoint() -> None:
    rows = 3_000
    frame = make_transactions(rows)
    frame[TARGET_COLUMN] = 0
    fraud_indices = np.arange(0, rows, 100)
    frame.loc[fraud_indices, TARGET_COLUMN] = 1
    frame = frame.loc[:, [*RAW_FEATURES, TARGET_COLUMN]]

    train, validation, test = split_dataset(
        frame, test_size=0.2, validation_size=0.2, random_state=42
    )

    assert len(train) + len(validation) + len(test) == rows
    assert len(test) == pytest.approx(rows * 0.2, abs=2)
    for split in (train, validation, test):
        assert split[TARGET_COLUMN].sum() > 0
        assert split.index.is_unique
    # Rows are not shared between splits.
    assert len(pd.concat([train, validation, test]).drop_duplicates()) == rows
