import unittest

import numpy as np
import pandas as pd

from prepare_fraud_data import (
    EXPECTED_COLUMNS,
    engineer_features,
    prepare_dataset,
)


def sample_transactions(rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        column: rng.normal(size=rows)
        for column in EXPECTED_COLUMNS
        if column not in ("Time", "Amount", "Class")
    }
    data["Time"] = np.arange(rows, dtype=float) * 900
    data["Amount"] = rng.lognormal(size=rows)
    data["Amount"][0] = 0
    data["Class"] = np.array([0, 1] * (rows // 2), dtype=int)
    return pd.DataFrame(data, columns=EXPECTED_COLUMNS)


class PrepareFraudDataTests(unittest.TestCase):
    def test_duplicates_and_zero_amounts_are_handled_as_expected(self) -> None:
        source = sample_transactions()
        source = pd.concat([source, source.iloc[[0]]], ignore_index=True)

        prepared = prepare_dataset(source)

        self.assertEqual(prepared.profile["duplicate_rows_removed"], 1)
        self.assertEqual(prepared.profile["zero_amount_transactions_retained"], 1)
        self.assertEqual(len(prepared.cleaned), 100)

    def test_split_is_stratified_and_engineered_features_are_used(self) -> None:
        prepared = prepare_dataset(sample_transactions())

        self.assertEqual(len(prepared.y_test), 20)
        self.assertEqual(prepared.y_test.value_counts().to_dict(), {0: 10, 1: 10})
        self.assertIn("Time_day_sin", prepared.X_train.columns)
        self.assertIn("Time_day_cos", prepared.X_train.columns)
        self.assertIn("Amount_log1p", prepared.X_train.columns)
        self.assertTrue(np.isfinite(prepared.X_train.to_numpy()).all())

    def test_explicit_missing_values_are_not_silently_imputed(self) -> None:
        source = sample_transactions()
        source.loc[0, "Amount"] = np.nan

        with self.assertRaisesRegex(ValueError, "missing values"):
            prepare_dataset(source)

    def test_invalid_target_values_are_rejected(self) -> None:
        source = sample_transactions()
        source.loc[0, "Class"] = 2

        with self.assertRaisesRegex(ValueError, "Class must contain only"):
            prepare_dataset(source)

    def test_feature_engineering_is_shared_and_excludes_target(self) -> None:
        source = sample_transactions()

        features = engineer_features(source)

        self.assertEqual(len(features), len(source))
        self.assertNotIn("Class", features.columns)
        self.assertIn("Time_day_sin", features.columns)
        self.assertIn("Amount_log1p", features.columns)
        self.assertAlmostEqual(features.loc[0, "Amount_log1p"], 0.0)

    def test_feature_engineering_rejects_missing_transaction_columns(self) -> None:
        source = sample_transactions().drop(columns="V1")

        with self.assertRaisesRegex(ValueError, "Missing transaction feature"):
            engineer_features(source)


if __name__ == "__main__":
    unittest.main()
