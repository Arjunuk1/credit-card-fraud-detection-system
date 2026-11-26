# Credit Card Fraud Detection

This project prepares transaction-level data for detecting fraudulent credit-card
transactions, trains and evaluates candidate classifiers, and provides a Streamlit
demo for scoring transactions. It uses the labelled ULB dataset: `Class` is 0 for
genuine transactions and 1 for fraud.

## Dataset

Use the ULB credit-card fraud dataset distributed as `creditcard.csv`:

- Source mirror: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Common version: 284,807 rows × 31 columns, including the `Class` target.
- The dataset contains transactions made by European cardholders over two days.
- `V1`–`V28` are PCA-transformed features. The original feature names and meanings
  are not provided in the public data, which preserves confidentiality.

Download the CSV and place it at `data/creditcard.csv`. The dataset and generated
artifacts are ignored by Git; do not commit the data file.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run the complete workflow

### 1. Prepare and profile the dataset

```bash
python prepare_fraud_data.py data/creditcard.csv
```

This validates the file, removes exact duplicate rows, checks missing values and
valid ranges, engineers features, ranks them, and creates a stratified 80:20 split.
The output is saved in `artifacts/` and includes a dataset profile, prepared
features and labels, rankings, and exploratory charts.

The program reports the measured duplicate count and compares it with the
commonly reported 1,081 rows; it does not assume every mirror has identical
contents. It rejects invalid ranges, non-finite values, explicit nulls, and
unexpected target labels rather than silently imputing or discarding data.
Zero-amount transactions are counted and retained because zero is not, by itself,
evidence of a missing value. Legitimate extreme values are not trimmed.

### 2. Train and evaluate models in the notebook

Open [CreditCard.ipynb](./CreditCard.ipynb) in VS Code or Jupyter, choose the
project Python environment, and run all cells. The notebook calls the same
`prepare_dataset` and `engineer_features` functions as the command-line pipeline;
it uses the same cleaned rows and 20% stratified holdout. It then splits the
remaining 80% into training and validation portions, benchmarks six classifiers,
selects by validation average precision, and evaluates the selected model once on
the untouched test set.

The notebook reports precision, recall, F1, average precision, and confusion
counts, and shows validation and test charts. It saves the fitted model and demo
data under `streamlit_demo/artifacts/`. These generated files are ignored by Git
and can be recreated by running the notebook.

### 3. Launch the fraud-prediction app

After running the notebook:

```bash
python -m streamlit run streamlit_demo/app.py
```

The model-backed app can score one transaction, accept a small batch CSV, and
show the held-out model results. It requires the generated model files from the
notebook.

The separate dataset-preparation dashboard is available with:

```bash
streamlit run credit_card_fraud_detection_system.py
```

Upload `creditcard.csv` there to inspect the profile and feature analysis; this
dashboard itself does not train a model.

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
