"""Feature engineering, preprocessing, and transaction explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import FEATURE_COLUMNS, RAW_FEATURES, V_COLUMNS


def validate_transaction_columns(
    frame: pd.DataFrame, *, require_target: bool = False
) -> None:
    """Raise a friendly error when a CSV is missing required columns."""

    required = [*RAW_FEATURES]
    if require_target:
        required.append("Class")

    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            "The transaction data is missing required columns: "
            + ", ".join(missing)
            + ". Expected columns are Time, V1-V28, Amount"
            + (", and Class." if require_target else ".")
        )


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate, coerce, and add the engineered features used by the models."""

    validate_transaction_columns(frame)
    prepared = frame.loc[:, RAW_FEATURES].copy()

    for column in RAW_FEATURES:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    prepared = prepared.replace([np.inf, -np.inf], np.nan)

    if prepared.isna().all(axis=1).any():
        raise ValueError("One or more transactions contain no usable feature values.")

    seconds = prepared["Time"].fillna(0.0).astype(float)
    hour_of_day = (seconds % 86_400.0) / 3_600.0
    prepared["hour_sin"] = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    prepared["hour_cos"] = np.cos(2.0 * np.pi * hour_of_day / 24.0)

    return prepared.loc[:, FEATURE_COLUMNS]


def build_preprocessor() -> ColumnTransformer:
    """Scale the raw features and pass through the cyclical time features."""

    v_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    time_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    amount_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("time", time_pipeline, ["Time"]),
            ("v_features", v_pipeline, V_COLUMNS),
            ("amount", amount_pipeline, ["Amount"]),
            ("cyclical_time", "passthrough", ["hour_sin", "hour_cos"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def legitimate_statistics(
    frame: pd.DataFrame, target: pd.Series, *, stats_columns: list[str] | None = None
) -> dict[str, dict[str, float]]:
    """Summary statistics for legitimate transactions, used for explanations."""

    columns = stats_columns or RAW_FEATURES
    legitimate = frame.loc[target == 0, columns]
    means = legitimate.mean(numeric_only=True)
    standard_deviations = legitimate.std(numeric_only=True).replace(0.0, 1.0)

    return {
        column: {
            "mean": float(means.get(column, 0.0)),
            "std": float(standard_deviations.get(column, 1.0)),
        }
        for column in columns
    }


def explain_transaction(
    transaction: pd.Series | dict[str, float],
    statistics: dict[str, dict[str, float]],
    *,
    top_n: int = 6,
) -> pd.DataFrame:
    """Rank features by how far they sit from normal legitimate behavior.

    This is a transparent heuristic for the dashboard, not a replacement for
    model-specific attribution such as SHAP.
    """

    values = pd.Series(transaction)
    rows: list[dict[str, float | str]] = []

    for feature, summary in statistics.items():
        if feature not in values:
            continue
        value = pd.to_numeric(values[feature], errors="coerce")
        if pd.isna(value):
            continue
        z_score = float((value - summary["mean"]) / summary["std"])
        rows.append(
            {
                "feature": feature,
                "value": float(value),
                "legitimate_mean": float(summary["mean"]),
                "z_score": z_score,
                "direction": "above normal" if z_score >= 0 else "below normal",
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "feature",
                "value",
                "legitimate_mean",
                "z_score",
                "direction",
            ]
        )

    explanation = pd.DataFrame(rows)
    explanation["distance"] = explanation["z_score"].abs().clip(upper=50.0)
    explanation = explanation.sort_values("distance", ascending=False).head(top_n)
    return explanation.drop(columns="distance").reset_index(drop=True)
