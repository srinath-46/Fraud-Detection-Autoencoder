"""Unit tests for dataset loading, schema validation, and EDA."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.eda import compute_eda_summary
from src.data.loader import (
    CREDITCARD_FEATURE_COLUMNS,
    inspect_file_metadata,
    load_dataset,
    validate_creditcard_dataframe,
)


@pytest.fixture
def sample_creditcard_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {col: rng.normal(size=20) for col in CREDITCARD_FEATURE_COLUMNS}
    data["Time"] = np.arange(20, dtype=float) * 10.0
    data["Amount"] = np.abs(rng.normal(loc=50.0, scale=20.0, size=20))
    data["Class"] = [0] * 18 + [1, 1]
    return pd.DataFrame(data)


def test_load_dataset_from_csv_and_zip(tmp_path: Path, sample_creditcard_df: pd.DataFrame) -> None:
    # Arrange
    csv_path = tmp_path / "creditcard.csv"
    sample_creditcard_df.to_csv(csv_path, index=False)

    zip_path = tmp_path / "creditcard.csv.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname="creditcard.csv")

    # Act
    df_csv = load_dataset(csv_path)
    df_zip = load_dataset(zip_path)

    # Assert
    assert df_csv.shape == (20, 31)
    assert df_zip.shape == (20, 31)
    assert list(df_zip.columns) == list(sample_creditcard_df.columns)


def test_load_dataset_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset("non_existent_dataset.csv")


def test_validate_creditcard_dataframe_valid(sample_creditcard_df: pd.DataFrame) -> None:
    report = validate_creditcard_dataframe(sample_creditcard_df, require_target=True)
    assert report.is_valid is True
    assert report.row_count == 20
    assert report.missing_values_total == 0
    assert report.duplicate_rows == 0


def test_validate_creditcard_dataframe_missing_column_fails(sample_creditcard_df: pd.DataFrame) -> None:
    broken = sample_creditcard_df.drop(columns=["V14"])
    report = validate_creditcard_dataframe(broken, require_target=True)
    assert report.is_valid is False
    assert "V14" in report.missing_required_columns


def test_validate_creditcard_dataframe_inference_without_target(sample_creditcard_df: pd.DataFrame) -> None:
    features_only = sample_creditcard_df.drop(columns=["Class"])
    report = validate_creditcard_dataframe(features_only, require_target=False)
    assert report.is_valid is True


def test_compute_eda_summary_outputs_expected_fields(
    tmp_path: Path, sample_creditcard_df: pd.DataFrame
) -> None:
    csv_path = tmp_path / "sample.csv"
    sample_creditcard_df.to_csv(csv_path, index=False)
    meta = inspect_file_metadata(csv_path)
    val = validate_creditcard_dataframe(sample_creditcard_df, require_target=True)

    summary = compute_eda_summary(sample_creditcard_df, "creditcard", "Class", meta, val)
    assert summary["shape"] == {"rows": 20, "columns": 31}
    assert summary["class_distribution"]["normal_0"] == 18
    assert summary["class_distribution"]["fraud_1"] == 2
    assert summary["class_distribution"]["fraud_percentage"] == 10.0
