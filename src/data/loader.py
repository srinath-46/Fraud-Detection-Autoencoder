"""Dataset loading, metadata inspection, and schema validation utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import zipfile

import pandas as pd


CREDITCARD_FEATURE_COLUMNS: List[str] = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
CREDITCARD_TARGET_COLUMN: str = "Class"

PAYSIM_COLUMNS: List[str] = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]
PAYSIM_TARGET_COLUMN: str = "isFraud"


@dataclass(frozen=True)
class FileMetadata:
    """Metadata describing a raw CSV or zipped CSV file on disk."""

    path: Path
    exists: bool
    file_format: str
    compressed_size_mb: float
    uncompressed_size_mb: Optional[float]
    archive_members: List[str]


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a loaded transaction DataFrame."""

    is_valid: bool
    row_count: int
    column_count: int
    missing_values_total: int
    missing_by_column: Dict[str, int]
    duplicate_rows: int
    missing_required_columns: List[str]
    non_numeric_columns: List[str]
    errors: List[str]


def inspect_file_metadata(file_path: str | Path) -> FileMetadata:
    """Inspect file existence, format, and disk/archive size."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")

    compressed_mb = round(path.stat().st_size / 1_000_000, 4)
    suffix = path.suffix.lower()

    if suffix == ".zip":
        with zipfile.ZipFile(path, "r") as zf:
            members = [info.filename for info in zf.infolist() if not info.is_dir()]
            uncompressed_bytes = sum(info.file_size for info in zf.infolist() if not info.is_dir())
        return FileMetadata(
            path=path,
            exists=True,
            file_format="zip",
            compressed_size_mb=compressed_mb,
            uncompressed_size_mb=round(uncompressed_bytes / 1_000_000, 4),
            archive_members=members,
        )

    return FileMetadata(
        path=path,
        exists=True,
        file_format=suffix.lstrip(".") or "unknown",
        compressed_size_mb=compressed_mb,
        uncompressed_size_mb=compressed_mb,
        archive_members=[],
    )


def load_dataset(file_path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load a transaction dataset from a .csv or single-CSV .zip archive."""
    meta = inspect_file_metadata(file_path)

    if meta.file_format == "zip":
        csv_members = [m for m in meta.archive_members if m.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly 1 CSV inside '{meta.path}', found {len(csv_members)}: {csv_members}"
            )
        with zipfile.ZipFile(meta.path, "r") as zf:
            with zf.open(csv_members[0]) as csv_stream:
                df = pd.read_csv(csv_stream, nrows=nrows)
    elif meta.file_format == "csv":
        df = pd.read_csv(meta.path, nrows=nrows)
    else:
        raise ValueError(f"Unsupported dataset format '{meta.file_format}' for {meta.path}")

    if df.empty:
        raise ValueError(f"Loaded dataset is empty: {meta.path}")
    return df


def validate_creditcard_dataframe(
    df: pd.DataFrame,
    require_target: bool = True,
    required_features: Sequence[str] = CREDITCARD_FEATURE_COLUMNS,
    target_column: str = CREDITCARD_TARGET_COLUMN,
) -> ValidationReport:
    """Validate Kaggle creditcard schema, numeric feature types, nulls, and duplicates."""
    errors: List[str] = []
    expected_cols = list(required_features) + ([target_column] if require_target else [])
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    present_numeric_expected = [col for col in expected_cols if col in df.columns]
    non_numeric_cols = [
        col
        for col in present_numeric_expected
        if not pd.api.types.is_numeric_dtype(df[col])
    ]
    if non_numeric_cols:
        errors.append(f"Non-numeric columns detected: {non_numeric_cols}")

    if require_target and target_column in df.columns and target_column not in non_numeric_cols:
        unique_targets = set(df[target_column].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}):
            errors.append(f"Unexpected target labels in '{target_column}': {sorted(unique_targets)}")

    missing_series = df.isna().sum()
    missing_by_col = {col: int(cnt) for col, cnt in missing_series.items() if cnt > 0}
    missing_total = int(missing_series.sum())
    dup_count = int(df.duplicated().sum())

    return ValidationReport(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        missing_values_total=missing_total,
        missing_by_column=missing_by_col,
        duplicate_rows=dup_count,
        missing_required_columns=missing_cols,
        non_numeric_columns=non_numeric_cols,
        errors=errors,
    )


def validate_generic_dataframe(
    df: pd.DataFrame,
    required_columns: Sequence[str],
    target_column: Optional[str] = None,
) -> ValidationReport:
    """Validate schema, missing values, and duplicates for general transaction logs (e.g. PaySim)."""
    errors: List[str] = []
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    if target_column and target_column in df.columns:
        unique_targets = set(df[target_column].dropna().unique().tolist())
        if not unique_targets.issubset({0, 1}):
            errors.append(f"Unexpected target labels in '{target_column}': {sorted(unique_targets)}")

    missing_series = df.isna().sum()
    missing_by_col = {col: int(cnt) for col, cnt in missing_series.items() if cnt > 0}
    missing_total = int(missing_series.sum())
    dup_count = int(df.duplicated().sum())

    return ValidationReport(
        is_valid=len(errors) == 0,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        missing_values_total=missing_total,
        missing_by_column=missing_by_col,
        duplicate_rows=dup_count,
        missing_required_columns=missing_cols,
        non_numeric_columns=[],
        errors=errors,
    )
