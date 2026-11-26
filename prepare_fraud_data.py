from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


EXPECTED_ROWS = 284_807
EXPECTED_DUPLICATES = 1_081
SECONDS_PER_DAY = 86_400
TARGET = "Class"
FEATURE_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
EXPECTED_COLUMNS = [*FEATURE_COLUMNS, TARGET]

PCA_DESCRIPTION = (
    "An anonymised PCA-transformed transaction feature; its original meaning "
    "is not available in the released dataset."
)
COLUMN_DESCRIPTIONS = {
    "Time": "Seconds elapsed since the first transaction in the dataset.",
    "Amount": "Transaction amount.",
    TARGET: "Target: 1 indicates fraud; 0 indicates a genuine transaction.",
    **{f"V{i}": PCA_DESCRIPTION for i in range(1, 29)},
}


@dataclass
class PreparedDataset:
    profile: dict[str, Any]
    cleaned: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_rankings: pd.DataFrame


def engineer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Validate transaction inputs and apply the shared model feature transforms."""
    if not transactions.columns.is_unique:
        raise ValueError("Transaction columns must have unique names.")

    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in transactions.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing transaction feature columns: " + ", ".join(missing_columns)
        )

    raw = transactions.loc[:, FEATURE_COLUMNS].copy()
    for column in FEATURE_COLUMNS:
        try:
            raw[column] = pd.to_numeric(raw[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Transaction feature {column!r} must contain numeric values."
            ) from error

    values = raw.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Transaction features must contain finite values.")
    if (raw[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount must be non-negative.")

    elapsed_day_seconds = raw["Time"] % SECONDS_PER_DAY
    angle = 2 * np.pi * elapsed_day_seconds / SECONDS_PER_DAY
    features = raw.drop(columns=["Time", "Amount"]).copy()
    features["Time_day_sin"] = np.sin(angle)
    features["Time_day_cos"] = np.cos(angle)
    features["Amount_log1p"] = np.log1p(raw["Amount"])
    return features


def prepare_dataset(
    source: pd.DataFrame, source_name: str = "uploaded CSV"
) -> PreparedDataset:
    """Validate, clean, engineer, split, scale, and rank a dataset."""
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(source.columns))
    extra_columns = sorted(set(source.columns) - set(EXPECTED_COLUMNS))
    if missing_columns or extra_columns:
        raise ValueError(
            "Unexpected dataset schema. "
            f"Missing columns: {missing_columns or 'none'}; "
            f"extra columns: {extra_columns or 'none'}."
        )

    data = source.loc[:, EXPECTED_COLUMNS].copy()
    null_counts = data.isna().sum()
    nulls_found = null_counts[null_counts > 0]
    if not nulls_found.empty:
        details = ", ".join(
            f"{column}: {int(count)}" for column, count in nulls_found.items()
        )
        raise ValueError(
            "Explicit missing values were found and were not silently imputed "
            f"or discarded: {details}."
        )

    for column in EXPECTED_COLUMNS:
        try:
            data[column] = pd.to_numeric(data[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError(f"Column {column!r} must contain numeric values.") from error

    values = data.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("The dataset contains infinite or non-finite values.")
    if (data["Time"] < 0).any():
        raise ValueError("Time must be non-negative.")
    if (data["Amount"] < 0).any():
        raise ValueError("Amount must be non-negative.")
    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("Class must contain only 0 (genuine) and 1 (fraud).")

    duplicate_count = int(data.duplicated().sum())
    cleaned = data.drop_duplicates(keep="first").reset_index(drop=True)
    if cleaned[TARGET].nunique() != 2:
        raise ValueError("Both Class values must remain after duplicate removal.")

    X = engineer_features(cleaned)
    y = cleaned[TARGET].astype("int64")

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = RobustScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(X_train_raw),
        columns=X.columns,
        index=X_train_raw.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test_raw),
        columns=X.columns,
        index=X_test_raw.index,
    )

    correlations = X_train_raw.corrwith(y_train).abs().fillna(0)
    mutual_information = mutual_info_classif(
        X_train_raw, y_train, random_state=42
    )
    rankings = pd.DataFrame(
        {
            "feature": X.columns,
            "absolute_pearson_correlation": correlations.reindex(X.columns).to_numpy(),
            "mutual_information": mutual_information,
        }
    )
    rankings["correlation_rank"] = rankings[
        "absolute_pearson_correlation"
    ].rank(ascending=False, method="min").astype("int64")
    rankings["mutual_information_rank"] = rankings["mutual_information"].rank(
        ascending=False, method="min"
    ).astype("int64")
    rankings = rankings.sort_values(
        "mutual_information_rank", ignore_index=True
    )

    original_dtypes = {column: str(source[column].dtype) for column in EXPECTED_COLUMNS}
    profile = {
        "source_file": source_name,
        "source_description": (
            "ULB credit-card transactions dataset (commonly distributed as "
            "creditcard.csv; Kaggle mirror: mlg-ulb/creditcardfraud)."
        ),
        "source_url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "reference_shape": [EXPECTED_ROWS, len(EXPECTED_COLUMNS)],
        "input_shape": [int(source.shape[0]), int(source.shape[1])],
        "input_shape_matches_reference": (
            int(source.shape[0]) == EXPECTED_ROWS
            and int(source.shape[1]) == len(EXPECTED_COLUMNS)
        ),
        "dtypes": original_dtypes,
        "columns": [
            {
                "name": column,
                "dtype": original_dtypes[column],
                "description": COLUMN_DESCRIPTIONS[column],
            }
            for column in EXPECTED_COLUMNS
        ],
        "duplicate_rows_removed": duplicate_count,
        "duplicate_count_matches_reference": duplicate_count == EXPECTED_DUPLICATES,
        "cleaned_shape": [int(cleaned.shape[0]), int(cleaned.shape[1])],
        "missing_values_before": {
            column: int(count) for column, count in null_counts.items()
        },
        "missing_values_after": int(cleaned.isna().sum().sum()),
        "zero_amount_transactions_retained": int(cleaned["Amount"].eq(0).sum()),
        "ranges": {
            column: {
                "min": float(cleaned[column].min()),
                "max": float(cleaned[column].max()),
            }
            for column in ("Time", "Amount", TARGET)
        },
        "class_counts_after_cleaning": {
            str(label): int(count)
            for label, count in cleaned[TARGET].value_counts().sort_index().items()
        },
        "input_categorical_features": [],
        "categorical_encoding": (
            "No input categorical columns exist in this dataset. Class is the "
            "binary target and is not one-hot encoded."
        ),
        "time_feature_note": (
            "Time_day_sin and Time_day_cos encode elapsed time modulo 24 hours. "
            "They do not represent local hour-of-day because the dataset has no "
            "clock-time anchor."
        ),
        "feature_columns": list(X.columns),
        "split": {
            "test_size": 0.2,
            "random_state": 42,
            "stratified": True,
            "train_rows": int(len(y_train)),
            "test_rows": int(len(y_test)),
            "train_class_counts": {
                str(label): int(count)
                for label, count in y_train.value_counts().sort_index().items()
            },
            "test_class_counts": {
                str(label): int(count)
                for label, count in y_test.value_counts().sort_index().items()
            },
            "scaler": "RobustScaler fitted on X_train only.",
            "feature_ranking_data": "Training split only.",
        },
    }

    return PreparedDataset(
        profile=profile,
        cleaned=cleaned,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_rankings=rankings,
    )


def save_artifacts(prepared: PreparedDataset, output_dir: Path) -> None:
    """Write reproducible CE-2 data and analysis artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_profile.json").write_text(
        json.dumps(prepared.profile, indent=2), encoding="utf-8"
    )
    prepared.cleaned.to_csv(
        output_dir / "cleaned_transactions.csv.gz",
        index=False,
        compression="gzip",
    )
    prepared.X_train.to_csv(
        output_dir / "X_train_scaled.csv.gz", index=False, compression="gzip"
    )
    prepared.X_test.to_csv(
        output_dir / "X_test_scaled.csv.gz", index=False, compression="gzip"
    )
    prepared.y_train.rename(TARGET).to_csv(
        output_dir / "y_train.csv", index=False
    )
    prepared.y_test.rename(TARGET).to_csv(
        output_dir / "y_test.csv", index=False
    )
    prepared.feature_rankings.to_csv(
        output_dir / "feature_rankings.csv", index=False
    )

    class_counts = prepared.cleaned[TARGET].value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.bar(["Genuine (0)", "Fraud (1)"], class_counts.reindex([0, 1], fill_value=0))
    axis.set(title="Transaction class distribution", ylabel="Transactions")
    fig.tight_layout()
    fig.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4))
    for label, group in prepared.cleaned.groupby(TARGET):
        axis.hist(
            np.log1p(group["Amount"]),
            bins=50,
            alpha=0.6,
            density=True,
            label="Fraud" if label == 1 else "Genuine",
        )
    axis.set(
        title="Log-transformed transaction amounts by class",
        xlabel="log1p(Amount)",
        ylabel="Density",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "amount_distribution.png", dpi=150)
    plt.close(fig)

    top_features = prepared.feature_rankings.head(15).sort_values(
        "mutual_information"
    )
    fig, axis = plt.subplots(figsize=(8, 6))
    axis.barh(top_features["feature"], top_features["mutual_information"])
    axis.set(title="Top 15 features by mutual information", xlabel="Mutual information")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the ULB transaction dataset for CE-2."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default="data/creditcard.csv",
        help="Path to the ULB creditcard.csv (default: data/creditcard.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory for prepared data and reports (default: artifacts).",
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    if not input_path.is_file():
        parser.error(
            f"Dataset not found at {input_path}. Download the ULB dataset and "
            "place creditcard.csv in data/."
        )

    source = pd.read_csv(input_path)
    prepared = prepare_dataset(source, source_name=str(input_path))
    save_artifacts(prepared, Path(args.output_dir))
    print(
        f"Prepared {len(prepared.cleaned):,} transactions; removed "
        f"{prepared.profile['duplicate_rows_removed']:,} exact duplicates. "
        f"Saved CE-2 outputs to {args.output_dir}."
    )


if __name__ == "__main__":
    main()
