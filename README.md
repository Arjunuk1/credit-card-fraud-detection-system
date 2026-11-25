# Credit Card Fraud Detection

This project prepares transaction-level data for detecting fraudulent credit-card
transactions. The CE-2 work profiles and validates the ULB dataset, removes exact
duplicate rows, engineers features, visualizes class and feature information, and
creates a stratified train/test split. It does **not** yet train or deploy a fraud
classifier.

## Dataset

Use the ULB credit-card fraud dataset distributed as `creditcard.csv`:

- Source mirror: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Common version: 284,807 rows × 31 columns, including the `Class` target.
- The dataset contains transactions made by European cardholders over two days.
- `V1`–`V28` are PCA-transformed features. The original feature names and meanings
  are not provided in the public data, which preserves confidentiality.

Download the CSV and place it at `data/creditcard.csv`. The dataset and generated
artifacts are ignored by Git; do not commit the data file.

## Run the CE-2 pipeline

```bash
python -m pip install -r requirements.txt
python prepare_fraud_data.py data/creditcard.csv
```

By default, outputs are saved in `artifacts/`:

- `dataset_profile.json`: source filename, shape, dtypes, column descriptions,
  value ranges, missing-value checks, class counts, and measured duplicate count.
- `cleaned_transactions.csv.gz`: rows after exact duplicate removal.
- `X_train_scaled.csv.gz`, `X_test_scaled.csv.gz`, `y_train.csv`, and `y_test.csv`:
  stratified 80:20 split; robust scaling is fitted on training data only.
- `feature_rankings.csv`: absolute Pearson correlation and mutual information,
  both computed using only the training split.
- `class_distribution.png`, `amount_distribution.png`, and
  `feature_importance.png`: exploratory analysis plots.

The program reports the measured duplicate count and compares it with the
commonly reported 1,081 rows; it does not assume every mirror has identical
contents. It rejects invalid ranges, non-finite values, explicit nulls, and
unexpected target labels rather than silently imputing or discarding data.
Zero-amount transactions are counted and retained because zero is not, by itself,
evidence of a missing value. Legitimate extreme values are not trimmed.

## Feature preparation notes

- `Time` is elapsed seconds from the first transaction, not a timestamp with a
  known clock-time anchor. The pipeline derives `Time_day_sin` and `Time_day_cos`
  from elapsed time modulo 24 hours. These encode a **relative** daily cycle and
  must not be interpreted as the customer's local hour of day.
- `Amount_log1p` is derived using `log1p(Amount)` to reduce amount skew.
- The input features are numeric. There are no native categorical input columns
  to label- or one-hot-encode; `Class` is the binary target and is not an input.
- The 80:20 split is stratified by `Class`. Feature ranking and `RobustScaler`
  fitting use training data only to avoid test-data leakage.

## Interactive data-preparation app

```bash
streamlit run credit_card_fraud_detection_system.py
```

Upload `creditcard.csv` to view the dataset profile, class distribution, and
feature rankings. The app reflects the CE-2 preparation milestone; it does not
claim to make live fraud predictions.
