"""Generate a synthetic dataset with the Kaggle credit-card schema.

This is useful for trying the dashboard or smoke-testing the training pipeline
without downloading the real dataset. Do not use the resulting model to make
real fraud decisions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import RAW_FEATURES, TARGET_COLUMN


def generate_demo_data(
    *,
    rows: int,
    fraud_rate: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    time_values = np.sort(rng.uniform(0.0, 172_800.0, rows))
    amount_values = rng.lognormal(mean=3.1, sigma=1.25, size=rows)
    v_features = rng.normal(0.0, 1.0, size=(rows, 28))

    fraud_count = max(1, int(round(rows * fraud_rate)))
    fraud_indices = rng.choice(rows, size=fraud_count, replace=False)

    # Push a handful of PCA-like features away from the legitimate distribution
    # so the synthetic problem has a learnable signal.
    shifts = {
        3: 1.4,
        9: -1.8,
        11: -2.1,
        13: -2.6,
        16: -1.9,
        17: 1.2,
    }
    for column_index, shift in shifts.items():
        v_features[fraud_indices, column_index] += shift + rng.normal(
            0.0, 0.35, size=fraud_count
        )

    amount_values[fraud_indices] *= rng.uniform(0.7, 1.8, size=fraud_count)

    frame = pd.DataFrame(v_features, columns=[f"V{i}" for i in range(1, 29)])
    frame.insert(0, "Time", time_values)
    frame.insert(len(frame.columns), "Amount", amount_values)
    frame[TARGET_COLUMN] = 0
    frame.loc[fraud_indices, TARGET_COLUMN] = 1

    return frame.loc[:, [*RAW_FEATURES, TARGET_COLUMN]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic demo data.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/demo_creditcard.csv"),
        help="Where to write the generated CSV.",
    )
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--fraud-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    data = generate_demo_data(
        rows=args.rows,
        fraud_rate=args.fraud_rate,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    fraud_count = int(data[TARGET_COLUMN].sum())
    print(
        f"Wrote {len(data):,} synthetic transactions "
        f"({fraud_count:,} fraud, {fraud_count / len(data):.3%}) "
        f"to {args.output}."
    )
