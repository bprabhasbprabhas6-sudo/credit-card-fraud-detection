# Credit card fraud detection dashboard

A complete, runnable fraud-detection project for the public
[Kaggle credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
It trains a supervised classifier and an unsupervised anomaly detector, combines
them into an explainable 0–100 risk score, and serves the result in a Streamlit
dashboard with real-time single-transaction scoring, batch CSV scoring, and
held-out model performance.

## Screenshots

These captures use the synthetic demo dataset from
`scripts/generate_demo_data.py`, so the scores and metrics are illustrative
rather than real model results.

| Single-transaction scoring | Batch CSV scoring |
| --- | --- |
| ![Risk assessment for a flagged sample](screenshots/01-score-transaction.png) | ![Batch scoring results](screenshots/05-batch-scoring.png) |

| Model performance | How the score is produced |
| --- | --- |
| ![Threshold metrics](screenshots/02-model-performance.png) | ![Model card and architecture](screenshots/04-about.png) |

![Risk-score distribution and precision-recall curve](screenshots/03-risk-charts.png)

## What it does

- **Supervised learning** — a `HistGradientBoostingClassifier` (also
  `LogisticRegression` or `RandomForestClassifier`) estimates the probability
  that a transaction is fraudulent from labelled history.
- **Anomaly detection** — an `IsolationForest` fitted only on legitimate
  transactions catches unusual behaviour that does not match known fraud.
- **Hybrid risk score** — 80% supervised probability + 20% normalised anomaly
  score, reported on a 0–100 scale with Low / Medium / High / Critical bands.
- **Honest evaluation** — stratified train / validation / test split. The alert
  threshold is tuned on validation and the final metrics are reported once on
  the held-out test split.
- **Dashboard** — score a sample or a manually entered transaction, upload a CSV
  for batch scoring, explore the precision/recall trade-off, and read the model
  and dataset cards.
- **Graceful setup** — if the dataset or model artifacts are missing, the app
  explains exactly how to create them instead of crashing.

## Quick start

### 1. Get the data

Download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at:

```
data/creditcard.csv
```

If you use the Kaggle CLI:

```powershell
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip
```

The dataset is about 150 MB and contains 284,807 transactions (492 fraudulent),
with columns `Time`, `V1`–`V28`, `Amount`, and `Class`.

### 2. Install dependencies

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3 -m pip install -r requirements.txt
```

On macOS/Linux, use `python3` instead of `py -3`. The app itself does not need a
virtual environment, but using one keeps the project isolated.

### 3. Train the model

```powershell
py -3 -m src.train --data data/creditcard.csv
```

Training writes these artifacts to `artifacts/`:

| File | Contents |
| --- | --- |
| `fraud_model.joblib` | Preprocessor, classifier, anomaly model, threshold, and training statistics |
| `metrics.json` | Dataset summary, split sizes, validation/test metrics, threshold |
| `test_scores.csv` | Per-transaction held-out scores used by the performance charts |
| `sample_transactions.csv` | A small labelled sample for the dashboard picker |

Training on the full dataset takes a few minutes on a laptop. Add `--fast` for a
quicker, slightly weaker run.

### 4. Run the dashboard

```powershell
py -3 -m streamlit run streamlit_app.py
```

Open the URL Streamlit prints (usually <http://localhost:8501>).

## Using the dashboard

- **Score transaction** — pick a held-out sample or enter `Time`, `Amount`, and
  `V1`–`V28` manually. You get the fraud probability, anomaly score, blended risk
  score, alert decision, and the features that deviate most from normal
  legitimate behaviour.
- **Batch scoring** — upload a CSV with the columns `Time`, `V1`–`V28`, and
  `Amount` (optionally `Class`). Results are sorted by risk and can be downloaded
  as `scored_transactions.csv`.
- **Model performance** — move the threshold slider to see precision, recall,
  F1, false positives/negatives, and the resulting confusion matrix on the test
  split.
- **About** — how the score is built, the model/dataset cards, and limitations.

## How the score is produced

1. `Time` is converted into cyclical time-of-day features (`hour_sin`,
   `hour_cos`). `Amount` is robust-scaled and the PCA features are standardised.
2. The classifier is trained on the labelled training split.
3. The isolation forest is fitted on legitimate training transactions only. Its
   raw scores are normalised with training quantiles so 0 means normal and 1
   means highly anomalous.
4. Risk score = `100 × (0.8 × P(fraud) + 0.2 × anomaly)`.
5. The alert threshold is chosen on the validation split to maximise F1, then
   applied unchanged to the test split.

Risk bands used by the UI: **Low** 0–29, **Medium** 30–59, **High** 60–84,
**Critical** 85–100. The band is descriptive; the alert itself uses the tuned
threshold.

## Training options

```text
py -3 -m src.train --help

--data PATH               Path to creditcard.csv (default: data/creditcard.csv)
--artifacts DIR           Where artifacts are written (default: artifacts/)
--model {hgb,logreg,rf}   Supervised classifier (default: hgb)
--test-size FLOAT         Fraction held out for the final test split (default: 0.15)
--validation-size FLOAT   Fraction used for threshold selection (default: 0.15)
--sample-per-class INT    Samples per class saved for the picker (default: 8)
--random-state INT        Random seed (default: 42)
--fast                    Fewer estimators for a quick run
```

Example with logistic regression:

```powershell
py -3 -m src.train --data data/creditcard.csv --model logreg --artifacts artifacts_logreg
```

If you write artifacts elsewhere, point the app at them:

```powershell
$env:CREDIT_CARD_ARTIFACTS = "artifacts_logreg"
py -3 -m streamlit run streamlit_app.py
```

`CREDIT_CARD_DATA` overrides the dataset path shown in the UI.

## Trying it without the Kaggle download

`scripts/generate_demo_data.py` creates a **synthetic** CSV with the same schema.
It is only for smoke tests and demos — a model trained on it is not meaningful
for real fraud detection.

```powershell
py -3 scripts/generate_demo_data.py --output data/demo_creditcard.csv --rows 50000
py -3 -m src.train --data data/demo_creditcard.csv --artifacts artifacts_demo --fast
$env:CREDIT_CARD_ARTIFACTS = "artifacts_demo"
$env:CREDIT_CARD_DEMO = "1"
py -3 -m streamlit run streamlit_app.py
```

`CREDIT_CARD_DEMO=1` shows a banner in the app so synthetic results are never
mistaken for the real model.

Keep demo artifacts in a separate directory so they are never mistaken for the
real model.

## Project structure

```
.
├── streamlit_app.py              # Dashboard entry point
├── src/
│   ├── config.py                 # Paths, feature lists, risk bands
│   ├── data.py                   # Loading, cleaning, splitting, sampling
│   ├── features.py               # Preprocessing pipeline and explanations
│   ├── metrics.py                # Metrics and threshold selection
│   ├── scoring.py                # Bundle loading and batch/single scoring
│   └── train.py                  # Training CLI
├── scripts/
│   └── generate_demo_data.py     # Synthetic data for smoke tests
├── tests/
│   └── test_pipeline.py          # Pure-logic tests
├── .streamlit/config.toml        # Dense dual light/dark theme
├── requirements.txt
└── artifacts/                    # Created by training (git-ignored)
```

## Tests

The pipeline tests do not need the Kaggle dataset or trained artifacts:

```powershell
py -3 -m pip install pytest
py -3 -m pytest -q
```

## Troubleshooting

- **`python3` opens the Microsoft Store** — use `py -3` on Windows.
- **“Dataset not found”** — put `creditcard.csv` at `data/creditcard.csv` or pass
  `--data` with the full path.
- **“Train the model first” in the app** — run the training command, then click
  **Reload model** in the sidebar (or rerun the app).
- **Model metrics look stale** — artifacts are cached; use **Reload model** after
  retraining so the new bundle, metrics, and scores are picked up.
- **Batch upload fails** — check that the CSV has `Time`, `V1`–`V28`, and
  `Amount`; extra columns such as `Class` are allowed.

## Limitations

- The Kaggle dataset is a historical sample, not a live payment stream.
- Fraud patterns drift; retrain and revalidate on recent data before deploying.
- A high risk score is a reason for manual review, not proof of fraud.
- The feature explanation compares a transaction with average legitimate
  behaviour; it is transparent but not a causal or model-specific attribution
  (such as SHAP).
- This prototype makes no external calls and stores no customer identifiers.
