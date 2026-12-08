"""Unit tests for data splitting and leakage-safe preprocessing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.preprocessing.pipeline import TransactionPreprocessor, split_normal_dev_and_test


@pytest.fixture
def synthetic_creditcard_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    n_normal = 100
    n_fraud = 10
    total = n_normal + n_fraud
    data = {col: rng.normal(loc=0.0, scale=1.0, size=total) for col in CREDITCARD_FEATURE_COLUMNS}
    data["Time"] = np.linspace(0, 10000, total)
    data["Amount"] = np.exp(rng.normal(loc=3.0, scale=1.0, size=total))
    data["Class"] = [0] * n_normal + [1] * n_fraud
    return pd.DataFrame(data)


def test_split_normal_dev_and_test_has_no_overlap_and_isolates_fraud(
    synthetic_creditcard_df: pd.DataFrame,
) -> None:
    # Add an explicit duplicate row to verify deduplication before splitting
    df_with_dup = pd.concat([synthetic_creditcard_df, synthetic_creditcard_df.iloc[[0]]], ignore_index=True)

    train_df, val_df, test_df, y_test, meta = split_normal_dev_and_test(
        df=df_with_dup,
        deduplicate=True,
        test_ratio=0.20,
        val_ratio_of_normal=0.20,
        random_seed=42,
    )

    assert meta["duplicates_removed"] == 1
    assert "Class" not in train_df.columns
    assert "Class" not in val_df.columns
    assert "Class" not in test_df.columns
    assert list(train_df.columns) == CREDITCARD_FEATURE_COLUMNS
    assert set(y_test.unique()).issubset({0, 1})
    assert (y_test == 1).sum() == 2  # 20% of 10 fraud cases

    # Zero duplicate overlap between splits
    train_tuples = set(map(tuple, train_df.to_numpy()))
    val_tuples = set(map(tuple, val_df.to_numpy()))
    test_tuples = set(map(tuple, test_df.to_numpy()))
    assert train_tuples.isdisjoint(val_tuples)
    assert train_tuples.isdisjoint(test_tuples)
    assert val_tuples.isdisjoint(test_tuples)


def test_preprocessor_fits_on_train_only_no_leakage(
    synthetic_creditcard_df: pd.DataFrame,
) -> None:
    train_df, val_df, test_df, _, _ = split_normal_dev_and_test(
        synthetic_creditcard_df, test_ratio=0.20, val_ratio_of_normal=0.20, random_seed=42
    )
    # Shift test_df dramatically; scaler statistics must NOT be affected
    shifted_test = test_df.copy()
    shifted_test["V1"] = shifted_test["V1"] + 1000.0

    prep = TransactionPreprocessor(scaler_type="standard", log1p_amount=True)
    X_train = prep.fit_transform(train_df)
    X_shifted_test = prep.transform(shifted_test)

    assert X_train.dtype == np.float32
    assert X_train.shape[1] == 30
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-5)
    assert X_shifted_test[:, 1].mean() > 100.0


def test_preprocessor_preserves_feature_order_when_columns_shuffled(
    synthetic_creditcard_df: pd.DataFrame,
) -> None:
    features_only = synthetic_creditcard_df.drop(columns=["Class"])
    shuffled = features_only.loc[:, list(reversed(CREDITCARD_FEATURE_COLUMNS))]

    prep = TransactionPreprocessor()
    X_ordered = prep.fit_transform(features_only)
    X_shuffled = prep.transform(shuffled)

    assert np.allclose(X_ordered, X_shuffled)


def test_preprocessor_handles_missing_values_and_rejects_bad_schema(
    tmp_path: Path, synthetic_creditcard_df: pd.DataFrame
) -> None:
    features_only = synthetic_creditcard_df.drop(columns=["Class"])
    prep = TransactionPreprocessor()
    prep.fit(features_only)

    # Save and reload round-trip
    saved_path = prep.save(tmp_path / "preprocessor.joblib")
    loaded = TransactionPreprocessor.load(saved_path)

    # Missing value at inference is imputed without NaN output
    with_nan = features_only.iloc[:5].copy()
    with_nan.loc[0, "V3"] = np.nan
    transformed = loaded.transform(with_nan)
    assert not np.isnan(transformed).any()

    # Missing required column raises ValueError
    with pytest.raises(ValueError, match="Missing required feature columns"):
        loaded.transform(with_nan.drop(columns=["Amount"]))

    # Non-numeric garbage string raises ValueError
    bad_val = with_nan.copy()
    bad_val["V1"] = bad_val["V1"].astype(object)
    bad_val.loc[1, "V1"] = "invalid_number"
    with pytest.raises(ValueError, match="non-numeric invalid value"):
        loaded.transform(bad_val)
