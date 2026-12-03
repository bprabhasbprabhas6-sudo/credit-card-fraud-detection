"""Project paths and shared constants.

The defaults can be overridden with environment variables so training and the
dashboard can point at a different dataset or artifact directory without code
changes.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = Path(
    os.environ.get("CREDIT_CARD_DATA", PROJECT_ROOT / "data" / "creditcard.csv")
).expanduser()

ARTIFACT_DIR = Path(
    os.environ.get("CREDIT_CARD_ARTIFACTS", PROJECT_ROOT / "artifacts")
).expanduser()

MODEL_PATH = ARTIFACT_DIR / "fraud_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"
TEST_SCORES_PATH = ARTIFACT_DIR / "test_scores.csv"
SAMPLE_TRANSACTIONS_PATH = ARTIFACT_DIR / "sample_transactions.csv"

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *V_COLUMNS, "Amount"]
TARGET_COLUMN = "Class"

# Cyclical time-of-day features are engineered from ``Time`` at scoring time.
FEATURE_COLUMNS = [*RAW_FEATURES, "hour_sin", "hour_cos"]

RISK_WEIGHTS = {"supervised": 0.8, "anomaly": 0.2}

# Fixed risk bands used by the dashboard. The alert decision itself uses the
# threshold selected on the validation set.
RISK_BANDS = [
    (0.0, 30.0, "Low"),
    (30.0, 60.0, "Medium"),
    (60.0, 85.0, "High"),
    (85.0, 100.01, "Critical"),
]

RISK_COLORS = {
    "Low": "#059669",
    "Medium": "#D97706",
    "High": "#EA580C",
    "Critical": "#DC2626",
}
