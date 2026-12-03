"""Interactive credit-card fraud detection dashboard.

Run with:
    py -3 -m streamlit run streamlit_app.py
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
import streamlit as st

from src.config import (
    DATA_PATH,
    METRICS_PATH,
    RISK_COLORS,
    SAMPLE_TRANSACTIONS_PATH,
    TARGET_COLUMN,
    TEST_SCORES_PATH,
    V_COLUMNS,
)
from src.features import explain_transaction
from src.metrics import evaluate_binary
from src.scoring import (
    load_bundle,
    risk_tier,
    score_transaction,
    score_transactions,
)

st.set_page_config(
    page_title="Credit card fraud detection",
    page_icon=":material/security:",
    layout="wide",
    initial_sidebar_state="expanded",
)

DISCLAIMER = (
    "This dashboard is a decision-support prototype. A fraud alert should be "
    "reviewed by a person and is not proof of fraud."
)

DEMO_MODE = os.environ.get("CREDIT_CARD_DEMO") == "1"


@st.cache_resource(show_spinner=False)
def get_bundle() -> dict[str, Any] | None:
    return load_bundle()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict[str, Any] | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_test_scores() -> pd.DataFrame | None:
    if not TEST_SCORES_PATH.exists():
        return None
    return pd.read_csv(TEST_SCORES_PATH)


@st.cache_data(show_spinner=False)
def get_samples() -> pd.DataFrame | None:
    if not SAMPLE_TRANSACTIONS_PATH.exists():
        return None
    return pd.read_csv(SAMPLE_TRANSACTIONS_PATH)


@st.cache_data(show_spinner=False, max_entries=3)
def score_batch(file_bytes: bytes) -> tuple[pd.DataFrame, dict[str, Any]]:
    bundle = get_bundle()
    if bundle is None:
        raise ValueError("Train the model before scoring transactions.")

    frame = pd.read_csv(io.BytesIO(file_bytes))
    if frame.empty:
        raise ValueError("The uploaded CSV is empty.")

    scores = score_transactions(bundle, frame)
    scored = pd.concat(
        [frame.reset_index(drop=True), scores.reset_index(drop=True)], axis=1
    )
    scored.insert(0, "row_id", np.arange(1, len(scored) + 1))

    summary = {
        "rows": int(len(scored)),
        "flagged": int(scored["flagged"].sum()),
        "critical": int((scored["risk_tier"] == "Critical").sum()),
        "flagged_amount": float(scored.loc[scored["flagged"], "Amount"].sum()),
    }
    if TARGET_COLUMN in scored.columns:
        summary["known_fraud"] = int(scored[TARGET_COLUMN].sum())
    return scored, summary


def clear_loaded_state() -> None:
    get_bundle.clear()
    get_metrics.clear()
    get_test_scores.clear()
    get_samples.clear()
    score_batch.clear()
    st.session_state.pop("last_score", None)


def format_probability(value: float) -> str:
    if value < 0.001:
        return "<0.1%"
    return f"{value:.1%}"


def format_currency(value: float) -> str:
    return f"${value:,.0f}"


def gauge_spec(score: float, tier: str) -> dict[str, Any]:
    color = RISK_COLORS.get(tier, RISK_COLORS["Critical"])
    return {
        "series": [
            {
                "type": "gauge",
                "startAngle": 210,
                "endAngle": -30,
                "min": 0,
                "max": 100,
                "radius": "95%",
                "center": ["50%", "58%"],
                "progress": {
                    "show": True,
                    "width": 14,
                    "itemStyle": {"color": color},
                },
                "axisLine": {
                    "lineStyle": {
                        "width": 14,
                        "color": [
                            [0.30, RISK_COLORS["Low"]],
                            [0.60, RISK_COLORS["Medium"]],
                            [0.85, RISK_COLORS["High"]],
                            [1.00, RISK_COLORS["Critical"]],
                        ],
                    }
                },
                "pointer": {
                    "show": True,
                    "length": "55%",
                    "width": 4,
                    "itemStyle": {"color": "#64748B"},
                },
                "anchor": {
                    "show": True,
                    "size": 10,
                    "itemStyle": {"color": color},
                },
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"distance": 18, "fontSize": 10, "color": "#64748B"},
                "title": {"offsetCenter": [0, "72%"], "fontSize": 12},
                "detail": {
                    "valueAnimation": True,
                    "fontSize": 30,
                    "fontWeight": 700,
                    "offsetCenter": [0, "35%"],
                    "formatter": "{value}",
                    "color": color,
                },
                "data": [{"value": round(score, 1), "name": tier}],
            }
        ]
    }


def render_sidebar(bundle: dict[str, Any] | None, metrics: dict[str, Any] | None) -> None:
    with st.sidebar:
        st.subheader("Model status")
        if bundle is None:
            st.badge("Not trained", icon=":material/warning:", color="orange")
            st.caption("Train the model to enable scoring.")
        else:
            st.badge("Model loaded", icon=":material/check_circle:", color="green")
            if DEMO_MODE:
                st.badge("Demo data", icon=":material/science:", color="orange")
            trained_at = str(bundle.get("trained_at", ""))[:10]
            st.caption(
                f"{bundle.get('model_name', 'Model')}"
                + (f" · trained {trained_at}" if trained_at else "")
            )
            threshold = float(bundle.get("risk_threshold", 50.0))
            st.caption(f"Alert threshold: {threshold:.0f}/100")
            weights = bundle.get("risk_weights", {})
            st.caption(
                "Blend: "
                f"{float(weights.get('supervised', 0.8)):.0%} supervised + "
                f"{float(weights.get('anomaly', 0.2)):.0%} anomaly"
            )
            if st.button(
                "Reload model",
                icon=":material/refresh:",
                width="stretch",
                help="Clear cached artifacts after retraining.",
            ):
                clear_loaded_state()
                st.rerun()

        st.divider()
        st.subheader("Dataset")
        if metrics and metrics.get("dataset"):
            dataset = metrics["dataset"]
            st.caption(
                f"{dataset.get('rows', 0):,} unique transactions · "
                f"{dataset.get('fraud_count', 0):,} fraud "
                f"({dataset.get('fraud_rate', 0.0):.2%})"
            )
            if dataset.get("duplicates_removed"):
                st.caption(
                    f"{dataset['duplicates_removed']:,} duplicate rows removed "
                    "before training."
                )
        else:
            st.caption(f"Expected dataset: {DATA_PATH}")

        st.divider()
        st.subheader("Risk bands")
        st.caption("Low 0–29 · Medium 30–59 · High 60–84 · Critical 85–100")
        st.caption(DISCLAIMER)

        with st.expander("Retrain the model", expanded=False):
            st.code(
                "py -3 -m src.train --data data/creditcard.csv",
                language="powershell",
            )
            st.caption("Use `python3` instead of `py -3` outside Windows.")


def render_setup() -> None:
    st.warning(
        "No trained model was found. Download the dataset and train the model "
        "to enable real-time scoring.",
        title="Train the model first",
        icon=":material/model_training:",
    )

    st.subheader("Quick start")
    st.markdown(
        """
1. Download `creditcard.csv` from the
   [Kaggle credit-card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Put it at `data/creditcard.csv` in this project.
3. Install the dependencies: `py -3 -m pip install -r requirements.txt`.
4. Train the model: `py -3 -m src.train --data data/creditcard.csv`.
5. Reload this page.
"""
    )
    st.code(
        "py -3 -m pip install -r requirements.txt\n"
        "py -3 -m src.train --data data/creditcard.csv\n"
        "py -3 -m streamlit run streamlit_app.py",
        language="powershell",
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        if DATA_PATH.exists():
            st.success(f"Dataset found at `{DATA_PATH}`.", icon=":material/check_circle:")
        else:
            st.info(
                f"Expected dataset path: `{DATA_PATH}`. "
                "The model can still be trained from another path with `--data`.",
                icon=":material/info:",
            )
        if st.button("Check again", icon=":material/refresh:"):
            clear_loaded_state()
            st.rerun()

    st.caption(
        "Optional: generate a synthetic dataset for a quick demo with "
        "`py -3 scripts/generate_demo_data.py`, then train with "
        "`--data data/demo_creditcard.csv`."
    )


def make_result(
    bundle: dict[str, Any],
    transaction: dict[str, float],
    *,
    source_label: str,
    actual_label: str | None = None,
) -> dict[str, Any]:
    scored = score_transaction(bundle, transaction)
    explanation = explain_transaction(transaction, bundle["training_stats"])
    return {
        **scored,
        "transaction": transaction,
        "source_label": source_label,
        "actual_label": actual_label,
        "explanation": explanation,
        "threshold": float(bundle.get("risk_threshold", 50.0)),
        "weights": bundle.get("risk_weights", {"supervised": 0.8, "anomaly": 0.2}),
    }


def preview_sample(bundle: dict[str, Any], sample: pd.Series) -> dict[str, Any]:
    """Score one labelled sample so the picker always has a matching result."""

    actual = "fraud" if int(sample[TARGET_COLUMN]) == 1 else "legitimate"
    transaction = sample.drop(labels=["sample_id", TARGET_COLUMN]).to_dict()
    return make_result(
        bundle,
        transaction,
        source_label=str(sample["sample_id"]),
        actual_label=actual,
    )


def render_score_result(result: dict[str, Any]) -> None:
    score = float(result["risk_score"])
    tier = str(result["risk_tier"])
    color = RISK_COLORS.get(tier, RISK_COLORS["Critical"])

    with st.container(border=True):
        with st.container(
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
        ):
            st.subheader("Risk assessment")
            st.badge(tier, color="red" if result["flagged"] else "green")
        st.caption(f"Input: {result['source_label']}")
        if result.get("actual_label"):
            st.caption(f"Actual label in the held-out test set: {result['actual_label']}")

        st.echarts_chart(
            gauge_spec(score, tier),
            height=250,
            alt=f"Risk gauge showing {score:.0f} out of 100, {tier.lower()} risk.",
        )

        with st.container(horizontal=True):
            st.metric(
                "Fraud probability",
                format_probability(float(result["p_fraud"])),
                border=True,
                help="Probability from the supervised classifier.",
            )
            st.metric(
                "Anomaly score",
                f"{float(result['anomaly_score']):.0%}",
                border=True,
                help="Normalised isolation-forest anomaly score.",
            )
            st.metric(
                "Risk score",
                f"{score:.0f}/100",
                border=True,
                help="Blend of supervised probability and anomaly score.",
            )

        threshold = float(result["threshold"])
        if result["flagged"]:
            st.error(
                f"Flag for manual review. The score is at or above the "
                f"{threshold:.0f}/100 alert threshold.",
                title=f"{tier} risk",
                icon=":material/priority_high:",
            )
        else:
            st.success(
                f"No fraud alert at the {threshold:.0f}/100 alert threshold.",
                title="Below alert threshold",
                icon=":material/check_circle:",
            )
        weights = result.get("weights") or {}
        supervised_weight = float(weights.get("supervised", 0.8))
        anomaly_weight = float(weights.get("anomaly", 0.2))
        st.caption(
            f"Risk score = {supervised_weight:.0%} supervised probability + "
            f"{anomaly_weight:.0%} anomaly score. "
            f"Alert threshold: {threshold:.0f}/100."
        )

        st.markdown("**Why this score?**")
        explanation = result.get("explanation")
        if explanation is None or explanation.empty:
            st.caption("No feature-level explanation is available.")
        else:
            st.dataframe(
                explanation,
                hide_index=True,
                column_config={
                    "feature": "Feature",
                    "value": st.column_config.NumberColumn("Value", format="%.4f"),
                    "legitimate_mean": st.column_config.NumberColumn(
                        "Legitimate mean", format="%.4f"
                    ),
                    "z_score": st.column_config.NumberColumn(
                        "Deviation (z)", format="%+.2f"
                    ),
                    "direction": "Direction",
                },
                alt="Features that deviate most from the average legitimate transaction.",
            )
            st.caption(
                "Deviation is measured against the mean and standard deviation of "
                "legitimate training transactions. It is a transparency aid, not a "
                "causal explanation."
            )


def render_manual_form() -> tuple[bool, dict[str, float]]:
    with st.form("manual_transaction_form", border=False):
        with st.container(horizontal=True):
            time_value = st.number_input(
                "Time (seconds)",
                min_value=0.0,
                max_value=1_000_000_000.0,
                value=0.0,
                step=1.0,
                key="manual_time",
                help="Seconds elapsed in the dataset's time window.",
            )
            amount_value = st.number_input(
                "Amount",
                min_value=0.0,
                max_value=100_000_000.0,
                value=100.0,
                step=1.0,
                format="%.2f",
                key="manual_amount",
            )

        with st.expander("PCA features (V1–V28)", expanded=False):
            values: dict[str, float] = {}
            columns = st.columns(2)
            for index, feature in enumerate(V_COLUMNS):
                with columns[index % 2]:
                    values[feature] = st.number_input(
                        feature,
                        min_value=-100.0,
                        max_value=100.0,
                        value=0.0,
                        step=0.01,
                        format="%.4f",
                        key=f"manual_{feature}",
                    )

        submitted = st.form_submit_button(
            "Score transaction",
            type="primary",
            icon=":material/bolt:",
            width="stretch",
            key="score_manual_button",
        )
        transaction = {"Time": float(time_value), "Amount": float(amount_value), **values}
        return submitted, transaction


def render_score_tab(bundle: dict[str, Any], samples: pd.DataFrame | None) -> None:
    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        with st.container(border=True):
            st.subheader("Score a transaction")
            st.caption(
                "Use a held-out sample or enter a transaction manually. Scoring "
                "runs locally and returns immediately."
            )

            input_mode = st.segmented_control(
                "Input mode",
                ["Sample", "Manual"],
                default="Sample",
                key="input_mode",
                width="stretch",
            )

            if input_mode == "Manual":
                submitted, transaction = render_manual_form()
                if submitted:
                    st.session_state["last_score"] = make_result(
                        bundle,
                        transaction,
                        source_label="Manual transaction",
                    )
            elif samples is None or samples.empty:
                st.info(
                    "No sample transactions were saved with this model. "
                    "Use manual entry instead.",
                    icon=":material/info:",
                )
                st.session_state.pop("last_score", None)
            else:
                sample_options = samples["sample_id"].tolist()
                previous = st.session_state.get("last_score")
                default_index = (
                    sample_options.index(previous["source_label"])
                    if previous
                    and previous.get("source_label") in sample_options
                    else 0
                )
                sample_choice = st.selectbox(
                    "Sample transaction",
                    sample_options,
                    index=default_index,
                    key="sample_transaction",
                )
                selected = samples.loc[samples["sample_id"] == sample_choice].iloc[0]
                actual_label = (
                    "fraud" if int(selected[TARGET_COLUMN]) == 1 else "legitimate"
                )
                st.caption(
                    f"Actual label in the held-out test set: **{actual_label}**. "
                    "The risk assessment updates as you pick a sample."
                )
                st.session_state["last_score"] = preview_sample(bundle, selected)

            st.caption(
                "No transaction data leaves this machine. Alerts are decision "
                "support, not automatic enforcement."
            )

    with right:
        result = st.session_state.get("last_score")
        if input_mode == "Manual" and (
            result is None or result.get("source_label") != "Manual transaction"
        ):
            result = None
        if result is None:
            st.info(
                "Submit the form to score a manual transaction."
                if input_mode == "Manual"
                else "Pick a sample to see its risk assessment.",
                icon=":material/insights:",
            )
        else:
            render_score_result(result)


def batch_column_config() -> dict[str, Any]:
    return {
        "row_id": st.column_config.NumberColumn("Row", format="%d"),
        "Time": st.column_config.NumberColumn("Time (s)", format="%d"),
        "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
        "Class": st.column_config.NumberColumn("Actual", format="%d"),
        "p_fraud": st.column_config.NumberColumn(
            "Fraud probability", format="percent"
        ),
        "anomaly_score": st.column_config.NumberColumn(
            "Anomaly score", format="percent"
        ),
        "risk_score": st.column_config.ProgressColumn(
            "Risk score", min_value=0, max_value=100, format="%.0f"
        ),
        "flagged": st.column_config.CheckboxColumn("Flagged"),
        "risk_tier": st.column_config.TextColumn("Risk band"),
        "V1": None,
        "V2": None,
        "V3": None,
        "V4": None,
        "V5": None,
        "V6": None,
        "V7": None,
        "V8": None,
        "V9": None,
        "V10": None,
        "V11": None,
        "V12": None,
        "V13": None,
        "V14": None,
        "V15": None,
        "V16": None,
        "V17": None,
        "V18": None,
        "V19": None,
        "V20": None,
        "V21": None,
        "V22": None,
        "V23": None,
        "V24": None,
        "V25": None,
        "V26": None,
        "V27": None,
        "V28": None,
    }


def render_batch_tab(bundle: dict[str, Any], samples: pd.DataFrame | None) -> None:
    st.subheader("Batch scoring")
    st.caption(
        "Upload a CSV with the columns `Time`, `V1`–`V28`, and `Amount`. "
        "Include `Class` only if you want to compare against known labels."
    )

    with st.container(horizontal=True, vertical_alignment="bottom"):
        uploaded = st.file_uploader(
            "Transactions CSV",
            type=["csv"],
            key="batch_upload",
            help="The file is scored in memory and is not uploaded to a third party.",
        )
        if samples is not None and not samples.empty:
            st.download_button(
                "Download sample CSV",
                samples.to_csv(index=False).encode("utf-8"),
                "sample_transactions.csv",
                "text/csv",
                icon=":material/download:",
                help="A small labelled sample in the expected CSV format.",
            )

    if uploaded is None:
        st.info(
            "Upload a transaction file to score it. The sample CSV is a good "
            "starting point.",
            icon=":material/upload_file:",
        )
        return

    try:
        with st.spinner("Scoring transactions…"):
            scored, summary = score_batch(uploaded.getvalue())
    except Exception as exc:  # noqa: BLE001 - the UI should explain bad uploads.
        st.error(
            str(exc),
            title="Could not score this file",
            icon=":material/error:",
        )
        return

    with st.container(horizontal=True):
        st.metric("Transactions", f"{summary['rows']:,}", border=True)
        st.metric("Flagged", f"{summary['flagged']:,}", border=True)
        st.metric("Critical band", f"{summary['critical']:,}", border=True)
        st.metric(
            "Flagged amount",
            format_currency(summary["flagged_amount"]),
            border=True,
        )
        if "known_fraud" in summary:
            st.metric("Known fraud", f"{summary['known_fraud']:,}", border=True)

    only_flagged = st.toggle(
        "Show flagged transactions only",
        value=False,
        key="batch_only_flagged",
    )
    view = scored.loc[scored["flagged"]] if only_flagged else scored
    view = view.sort_values("risk_score", ascending=False).reset_index(drop=True)

    column_order = [
        "row_id",
        "Time",
        "Amount",
        "p_fraud",
        "anomaly_score",
        "risk_score",
        "flagged",
        "risk_tier",
    ]
    if TARGET_COLUMN in view.columns:
        column_order.insert(3, TARGET_COLUMN)

    st.caption(f"Showing {len(view):,} of {len(scored):,} transactions.")
    st.dataframe(
        view,
        hide_index=True,
        column_order=column_order,
        column_config=batch_column_config(),
        height=460,
        key="batch_results",
        alt="Scored transactions sorted from highest to lowest risk.",
    )

    st.download_button(
        "Download scored CSV",
        scored.to_csv(index=False).encode("utf-8"),
        "scored_transactions.csv",
        "text/csv",
        icon=":material/download:",
        type="primary",
        width="stretch",
    )


def score_distribution_option(test_scores: pd.DataFrame) -> dict[str, Any]:
    bins = np.arange(0, 101, 10)
    labels = [f"{bins[i]}–{bins[i + 1] - 1}" for i in range(len(bins) - 1)]
    binned = pd.cut(
        test_scores["risk_score"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )
    counts = pd.crosstab(binned, test_scores[TARGET_COLUMN]).reindex(
        labels, fill_value=0
    )
    shares = counts.div(counts.sum(axis=0).replace(0, 1), axis=1) * 100
    wide = pd.DataFrame(
        {
            "Risk score": labels,
            "Legitimate": shares.get(0, pd.Series(0.0, index=labels)).to_numpy(),
            "Fraud": shares.get(1, pd.Series(0.0, index=labels)).to_numpy(),
        }
    )

    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f%%"},
        "dataset": {"source": wide},
        "xAxis": {"type": "category", "name": "Risk score"},
        "yAxis": {
            "type": "value",
            "name": "Share of class",
            "axisLabel": {"formatter": "{value}%"},
        },
        "series": [
            {
                "type": "bar",
                "name": "Legitimate",
                "encode": {"x": "Risk score", "y": "Legitimate"},
            },
            {
                "type": "bar",
                "name": "Fraud",
                "encode": {"x": "Risk score", "y": "Fraud"},
            },
        ],
    }


def precision_recall_option(
    test_scores: pd.DataFrame, live_metrics: dict[str, Any]
) -> dict[str, Any]:
    precision, recall, _ = precision_recall_curve(
        test_scores[TARGET_COLUMN], test_scores["risk_score"] / 100.0
    )
    step = max(1, len(recall) // 300)
    curve = pd.DataFrame(
        {"Recall": recall[::step], "Precision": precision[::step]}
    )

    return {
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Recall"},
        "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Precision"},
        "dataset": {"source": curve},
        "series": [
            {
                "type": "line",
                "name": "Precision-recall",
                "encode": {"x": "Recall", "y": "Precision"},
                "showSymbol": False,
                "smooth": True,
                "areaStyle": {"opacity": 0.12},
            },
            {
                "type": "scatter",
                "name": "Current threshold",
                "symbolSize": 10,
                "itemStyle": {"color": "#DC2626"},
                "data": [
                    {
                        "value": [
                            float(live_metrics["recall"]),
                            float(live_metrics["precision"]),
                        ]
                    }
                ],
            },
        ],
    }


def render_performance_tab(
    bundle: dict[str, Any], metrics: dict[str, Any] | None
) -> None:
    test_scores = get_test_scores()
    if metrics is None or test_scores is None:
        st.info(
            "Performance details are not available. Retrain the model to write "
            "the evaluation artifacts.",
            icon=":material/info:",
        )
        return

    saved_threshold = float(metrics["risk"]["threshold"])
    live_metrics = evaluate_binary(
        test_scores[TARGET_COLUMN], test_scores["risk_score"], saved_threshold
    )

    st.subheader("Model performance")
    st.caption(
        "Metrics are measured on the held-out test split. Adjust the threshold "
        "to see the precision/recall trade-off for your review capacity."
    )

    threshold = st.slider(
        "Alert threshold",
        min_value=0,
        max_value=100,
        value=int(round(saved_threshold)),
        step=1,
        format="%d/100",
        help="Transactions at or above this risk score are flagged.",
        key="performance_threshold",
    )
    live_metrics = evaluate_binary(
        test_scores[TARGET_COLUMN], test_scores["risk_score"], float(threshold)
    )

    with st.container(horizontal=True):
        st.metric("Precision", format_probability(live_metrics["precision"]), border=True)
        st.metric("Recall", format_probability(live_metrics["recall"]), border=True)
        st.metric("F1", f"{live_metrics['f1']:.3f}", border=True)
        st.metric("False positives", f"{live_metrics['false_positives']:,}", border=True)
        st.metric("False negatives", f"{live_metrics['false_negatives']:,}", border=True)
    st.caption(
        f"At {threshold}/100, {live_metrics['alerts']:,} of "
        f"{live_metrics['transaction_count']:,} test transactions are flagged. "
        f"Saved threshold: {saved_threshold:.0f}/100."
    )

    matrix = pd.DataFrame(
        live_metrics["confusion_matrix"],
        index=["Actual legitimate", "Actual fraud"],
        columns=["Predicted legitimate", "Predicted fraud"],
    )
    st.table(
        matrix,
        border="horizontal",
        width="content",
        alt="Confusion matrix at the selected alert threshold.",
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        with st.container(border=True):
            st.subheader("Risk-score distribution")
            st.echarts_chart(
                score_distribution_option(test_scores),
                height=340,
                alt="Share of legitimate and fraudulent test transactions in each risk-score band.",
            )
    with chart_right:
        with st.container(border=True):
            st.subheader("Precision–recall curve")
            st.echarts_chart(
                precision_recall_option(test_scores, live_metrics),
                height=340,
                alt="Precision-recall curve on the test split, with the selected threshold marked.",
            )

    st.subheader("Highest-risk test transactions")
    top = test_scores.nlargest(20, "risk_score").copy()
    top["actual"] = top[TARGET_COLUMN].map({0: "Legitimate", 1: "Fraud"})
    top["risk_tier"] = risk_tier(top["risk_score"])
    st.dataframe(
        top[
            [
                "Time",
                "Amount",
                "actual",
                "p_fraud",
                "anomaly_score",
                "risk_score",
                "risk_tier",
                "flagged",
            ]
        ],
        hide_index=True,
        column_config={
            "Time": st.column_config.NumberColumn("Time (s)", format="%d"),
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "actual": "Actual",
            "p_fraud": st.column_config.NumberColumn(
                "Fraud probability", format="percent"
            ),
            "anomaly_score": st.column_config.NumberColumn(
                "Anomaly score", format="percent"
            ),
            "risk_score": st.column_config.ProgressColumn(
                "Risk score", min_value=0, max_value=100, format="%.0f"
            ),
            "risk_tier": "Risk band",
            "flagged": st.column_config.CheckboxColumn("Flagged"),
        },
        alt="The twenty highest-risk transactions in the test split.",
    )


def render_about_tab(bundle: dict[str, Any], metrics: dict[str, Any] | None) -> None:
    st.subheader("How the score is produced")
    st.markdown(
        """
The dashboard combines two complementary signals:

1. **Supervised classifier** — learns from labelled historical transactions and
   estimates the probability that a transaction is fraudulent.
2. **Isolation forest** — an unsupervised anomaly detector fitted on legitimate
   transactions. It flags behaviour that is unusual even if it does not match a
   previously seen fraud pattern.

The two signals are blended into a 0–100 risk score. The alert threshold is
selected on a validation split to maximise F1, then evaluated once on the
held-out test split.
"""
    )

    if metrics is None:
        st.info("Model-card details are not available.")
        return

    dataset = metrics.get("dataset", {})
    split = metrics.get("split", {})
    evaluation = metrics.get("evaluation", {}).get("test", {}).get("hybrid", {})
    weights = metrics.get("risk", {}).get("weights", {})
    risk_blend = (
        f"{float(weights.get('supervised', 0.8)):.0%} supervised + "
        f"{float(weights.get('anomaly', 0.2)):.0%} anomaly"
    )

    card_left, card_right = st.columns(2, gap="large")
    with card_left:
        with st.container(border=True):
            st.subheader("Model card")
            st.table(
                {
                    "Model": metrics.get("model_name", "Unknown"),
                    "Training rows": f"{split.get('train', 0):,}",
                    "Validation rows": f"{split.get('validation', 0):,}",
                    "Test rows": f"{split.get('test', 0):,}",
                    "Alert threshold": f"{metrics['risk']['threshold']:.0f}/100",
                    "Risk blend": risk_blend,
                    "Trained at": str(metrics.get("trained_at", ""))[:19].replace(
                        "T", " "
                    ),
                },
                border="horizontal",
                width="content",
                alt="Model card.",
            )
    with card_right:
        with st.container(border=True):
            st.subheader("Dataset card")
            st.table(
                {
                    "Unique transactions": f"{dataset.get('rows', 0):,}",
                    "Fraud transactions": f"{dataset.get('fraud_count', 0):,}",
                    "Fraud prevalence": f"{dataset.get('fraud_rate', 0.0):.2%}",
                    "Duplicates removed": f"{dataset.get('duplicates_removed', 0):,}",
                    "Time span": f"{dataset.get('time_span_hours', 0):,.0f} hours",
                    "Mean amount": format_currency(dataset.get("amount_mean", 0.0)),
                    "Median amount": format_currency(dataset.get("amount_median", 0.0)),
                },
                border="horizontal",
                width="content",
                alt="Dataset card.",
            )

    with st.container(border=True):
        st.subheader("Held-out test performance")
        with st.container(horizontal=True):
            st.metric("PR-AUC", f"{evaluation.get('pr_auc', 0):.3f}", border=True)
            st.metric("ROC-AUC", f"{evaluation.get('roc_auc', 0):.3f}", border=True)
            st.metric("Precision", format_probability(evaluation.get("precision", 0)), border=True)
            st.metric("Recall", format_probability(evaluation.get("recall", 0)), border=True)
            st.metric("F1", f"{evaluation.get('f1', 0):.3f}", border=True)

    st.subheader("Limitations")
    st.markdown(
        """
- The Kaggle dataset is a historical sample, not a live payment stream.
- Fraud patterns drift; retrain and revalidate on recent data before deploying.
- A high risk score is a reason for review, not proof of fraud.
- The feature explanation compares a transaction with the average legitimate
  transaction; it is not a causal or model-specific attribution.
- This prototype stores no customer identifiers and makes no external calls.
"""
    )

    with st.expander("Retrain or inspect the artifacts", expanded=False):
        st.code(
            "py -3 -m src.train --data data/creditcard.csv\n"
            "py -3 -m streamlit run streamlit_app.py",
            language="powershell",
        )
        st.caption(f"Artifacts directory: `{METRICS_PATH.parent}`")
        st.caption(f"Dataset path: `{DATA_PATH}`")


bundle = get_bundle()
metrics = get_metrics()
if metrics is None and bundle is not None:
    metrics = bundle.get("metrics")
samples = get_samples() if bundle is not None else None

render_sidebar(bundle, metrics)

with st.container(
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
):
    st.markdown("# :material/security: Credit card fraud detection")
    with st.container(horizontal=True):
        if bundle is not None:
            st.badge("Model ready", icon=":material/check_circle:", color="green")
        st.badge("Real-time scoring", icon=":material/bolt:", color="blue")
        st.badge("Hybrid ML", icon=":material/hub:", color="violet")

st.caption(
    "Supervised learning + anomaly detection + an explainable 0–100 risk score. "
    "Use the sample picker or enter a transaction to score it instantly."
)

if DEMO_MODE:
    st.warning(
        "This dashboard is running on synthetic demo data, so the scores and "
        "metrics are not meaningful for real fraud decisions. Train on the "
        "Kaggle dataset to replace this model.",
        title="Demo mode",
        icon=":material/science:",
    )

if bundle is None:
    render_setup()
    st.stop()

if metrics is not None:
    dataset = metrics.get("dataset", {})
    test = metrics.get("evaluation", {}).get("test", {}).get("hybrid", {})
    with st.container(horizontal=True):
        st.metric(
            "Test transactions",
            f"{int(test.get('transaction_count', 0)):,}",
            border=True,
            help="Size of the held-out test split.",
        )
        st.metric(
            "Fraud prevalence",
            f"{float(dataset.get('fraud_rate', 0.0)):.2%}",
            border=True,
            help="Share of fraudulent transactions in the cleaned dataset.",
        )
        st.metric(
            "PR-AUC",
            f"{float(test.get('pr_auc', 0.0)):.3f}",
            border=True,
            help="Precision-recall area under the curve on the test split.",
        )
        st.metric(
            "Recall",
            f"{float(test.get('recall', 0.0)):.1%}",
            border=True,
            help="Share of test frauds captured at the saved threshold.",
        )

score_tab, batch_tab, performance_tab, about_tab = st.tabs(
    ["Score transaction", "Batch scoring", "Model performance", "About"],
    on_change="rerun",
    key="workspace",
)

if score_tab.open:
    with score_tab:
        render_score_tab(bundle, samples)

if batch_tab.open:
    with batch_tab:
        render_batch_tab(bundle, samples)

if performance_tab.open:
    with performance_tab:
        render_performance_tab(bundle, metrics)

if about_tab.open:
    with about_tab:
        render_about_tab(bundle, metrics)
