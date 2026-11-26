from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from prepare_fraud_data import FEATURE_COLUMNS, engineer_features

RAW_COLUMNS = FEATURE_COLUMNS
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"



def engineer(frame):
    """Use the shared project feature transformations for training and scoring."""
    return engineer_features(frame)


def score_records(model, transactions):
    features = engineer(transactions)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(features)[:, 1]
        threshold = 0.5
        score_label = "Fraud model score (0–1)"
    else:
        scores = model.decision_function(features)
        threshold = 0
        score_label = "Fraud model score"
    return scores, scores > threshold, score_label


def load_model():
    return joblib.load(ARTIFACTS / "fraud_model.joblib")


def show_one(model, transaction):
    scores, flags, label = score_records(model, transaction)
    result, value = st.columns(2)
    result.metric("Prediction", "Flagged as fraud" if flags[0] else "Genuine")
    value.metric(label, f"{scores[0]:.3f}")
    st.caption("For this course demo, use benchmark records or synthetic transactions.")


def app():
    st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")
    st.title("Credit Card Fraud Detection")
    try:
        model = st.cache_resource(load_model)()
        metrics = json.loads((ARTIFACTS / "metrics.json").read_text())
        examples = pd.read_csv(ARTIFACTS / "demo_transactions.csv")
    except FileNotFoundError:
        st.error("Model files are missing. Run all project notebook cells to regenerate them.")
        st.stop()

    st.caption(f"CE-2 project demo · {metrics['winner']}")
    demo, upload, performance = st.tabs(["Single transaction", "CSV batch", "Model results"])

    with demo:
        source = st.radio("Transaction source", ["Dataset example", "Manual input"], horizontal=True)
        if source == "Dataset example":
            name = st.selectbox("Transaction", examples["Example"])
            row = examples.loc[examples["Example"] == name]
            st.write(f"Dataset label: **{'Fraud' if row['Class'].iloc[0] == 1 else 'Genuine'}**")
            if st.button("Score transaction", type="primary"):
                show_one(model, row)
            with st.expander("View inputs"):
                st.dataframe(row[RAW_COLUMNS], hide_index=True)
        else:
            st.caption("Enter elapsed seconds, amount, and the 28 anonymized PCA features used by the benchmark.")
            with st.form("transaction"):
                columns = st.columns(3)
                inputs = {}
                for index, column in enumerate(RAW_COLUMNS):
                    inputs[column] = columns[index % 3].number_input(column, value=0.0, format="%.6f")
                submitted = st.form_submit_button("Score transaction", type="primary")
            if submitted:
                try:
                    show_one(model, pd.DataFrame([inputs]))
                except ValueError as error:
                    st.error(str(error))

    with upload:
        st.write("Upload a CSV with Time, V1–V28, and Amount. An optional Class column is ignored.")
        template = examples.loc[:, RAW_COLUMNS].to_csv(index=False)
        st.download_button("Download example CSV", template, "example_transactions.csv", "text/csv")
        file = st.file_uploader("Transaction CSV", type=["csv"])
        if file and st.button("Score CSV", type="primary"):
            try:
                transactions = pd.read_csv(file, nrows=5001)
                if transactions.empty or len(transactions) > 5000:
                    raise ValueError("Upload a CSV with 1–5,000 transaction rows.")
                scores, flags, label = score_records(model, transactions)
                results = transactions[RAW_COLUMNS].copy()
                results["Prediction"] = np.where(flags, "Fraud", "Genuine")
                results[label] = scores
                st.write(f"Flagged **{int(flags.sum()):,}** of **{len(flags):,}** transactions.")
                st.dataframe(results, hide_index=True)
                st.download_button("Download predictions", results.to_csv(index=False),
                                   "fraud_predictions.csv", "text/csv")
            except (UnicodeDecodeError, ValueError) as error:
                st.error(str(error))

    with performance:
        test = metrics["test_results"]
        st.subheader("Held-out test results")
        for column, label, key in zip(st.columns(4), ["Accuracy", "Fraud precision", "Fraud recall", "Fraud F1"],
                                      ["accuracy", "precision", "recall", "f1"]):
            column.metric(label, f"{test[key]:.2%}")
        st.image(str(ARTIFACTS / "test_results.png"))
        st.subheader("Validation benchmark")
        results = pd.DataFrame(metrics["validation_results"]).rename(columns={"model": "Model"})
        keys = ["Model", "accuracy", "precision", "recall", "f1", "average_precision"]
        st.dataframe(results[keys], hide_index=True)
        st.caption("Validation average precision selected the model; the held-out test set was used only for final evaluation.")


if __name__ == "__main__":
    app()
