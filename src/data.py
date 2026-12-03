"""Dataset loading, validation, splitting, and sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RAW_FEATURES, TARGET_COLUMN
from src.features import validate_transaction_columns


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the Kaggle credit-card dataset and return a clean frame + summary."""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it "
            "at data/creditcard.csv."
        )

    frame = pd.read_csv(dataset_path)
    validate_transaction_columns(frame, require_target=True)

    frame = frame.loc[:, [*RAW_FEATURES, TARGET_COLUMN]].copy()
    for column in RAW_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame[TARGET_COLUMN] = pd.to_numeric(frame[TARGET_COLUMN], errors="coerce")

    original_rows = len(frame)
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=[TARGET_COLUMN])
    frame[TARGET_COLUMN] = frame[TARGET_COLUMN].astype(int)

    invalid_targets = ~frame[TARGET_COLUMN].isin([0, 1])
    if invalid_targets.any():
        raise ValueError("Class must contain only 0 (legitimate) and 1 (fraud).")

    duplicate_count = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().reset_index(drop=True)

    if frame.empty:
        raise ValueError("The dataset is empty after removing duplicates.")

    summary = summarize_dataset(
        frame,
        original_rows=original_rows,
        duplicates_removed=duplicate_count,
    )
    return frame, summary


def summarize_dataset(
    frame: pd.DataFrame,
    *,
    original_rows: int | None = None,
    duplicates_removed: int = 0,
) -> dict[str, Any]:
    """Build the dataset summary shown in the dashboard."""

    fraud_count = int((frame[TARGET_COLUMN] == 1).sum())
    total_rows = int(len(frame))
    time_span_hours = float(frame["Time"].max() / 3_600.0) if total_rows else 0.0

    return {
        "source_rows": int(original_rows if original_rows is not None else total_rows),
        "rows": total_rows,
        "fraud_count": fraud_count,
        "legitimate_count": total_rows - fraud_count,
        "fraud_rate": float(fraud_count / total_rows) if total_rows else 0.0,
        "duplicates_removed": int(duplicates_removed),
        "time_span_hours": time_span_hours,
        "amount_mean": float(frame["Amount"].mean()) if total_rows else 0.0,
        "amount_median": float(frame["Amount"].median()) if total_rows else 0.0,
        "amount_max": float(frame["Amount"].max()) if total_rows else 0.0,
    }


def split_dataset(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.15,
    validation_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/validation/test splits.

    ``validation_size`` is the fraction of the full dataset. The test split is
    taken first, then the validation split is taken from the remainder.
    """

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1.")

    stratify_target = frame[TARGET_COLUMN]
    if stratify_target.value_counts().min() < 3:
        stratify_target = None

    train_validation, test = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    relative_validation_size = validation_size / (1.0 - test_size)
    if stratify_target is not None:
        train_stratify = train_validation[TARGET_COLUMN]
        if train_stratify.value_counts().min() < 3:
            train_stratify = None
    else:
        train_stratify = None

    train, validation = train_test_split(
        train_validation,
        test_size=relative_validation_size,
        random_state=random_state,
        stratify=train_stratify,
    )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def select_sample_transactions(
    test_frame: pd.DataFrame, *, per_class: int = 8, random_state: int = 42
) -> pd.DataFrame:
    """Pick a small set of labelled examples for the dashboard's sample picker."""

    samples: list[pd.DataFrame] = []
    for label, display_name in ((0, "Legitimate"), (1, "Fraud")):
        subset = test_frame.loc[test_frame[TARGET_COLUMN] == label]
        if subset.empty:
            continue
        chosen = subset.sample(
            n=min(per_class, len(subset)), random_state=random_state
        ).copy()
        chosen.insert(0, "sample_id", [f"{display_name} sample {i}" for i in range(1, len(chosen) + 1)])
        samples.append(chosen)

    if not samples:
        return pd.DataFrame(columns=["sample_id", *RAW_FEATURES, TARGET_COLUMN])

    return pd.concat(samples, ignore_index=True)
