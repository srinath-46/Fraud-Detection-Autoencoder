"""Leakage-safe data splitting and preprocessing pipeline."""

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.data.loader import (
    CREDITCARD_FEATURE_COLUMNS,
    CREDITCARD_TARGET_COLUMN,
    load_dataset,
    validate_creditcard_dataframe,
)


class TransactionPreprocessor:
    """Reusable, leakage-safe tabular preprocessor for transaction features.

    Enforces exact feature column ordering, optional log1p compression of
    non-negative transaction amounts, median imputation, and feature scaling
    fitted strictly on training data.
    """

    def __init__(
        self,
        feature_columns: Sequence[str] = CREDITCARD_FEATURE_COLUMNS,
        scaler_type: str = "standard",
        log1p_amount: bool = True,
    ) -> None:
        self.feature_columns: List[str] = list(feature_columns)
        self.scaler_type: str = scaler_type
        self.log1p_amount: bool = log1p_amount

        self.imputer = SimpleImputer(strategy="median")
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Use 'standard' or 'robust'.")

        self.is_fitted: bool = False

    def _prepare_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Validate required feature columns, enforce order, and coerce numeric values."""
        missing_cols = [col for col in self.feature_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required feature columns: {missing_cols}")

        ordered = df.loc[:, self.feature_columns].copy()
        for col in self.feature_columns:
            if not pd.api.types.is_numeric_dtype(ordered[col]):
                converted = pd.to_numeric(ordered[col], errors="coerce")
                invalid_mask = converted.isna() & ordered[col].notna()
                if invalid_mask.any():
                    bad_count = int(invalid_mask.sum())
                    raise ValueError(
                        f"Column '{col}' contains {bad_count} non-numeric invalid value(s)."
                    )
                ordered[col] = converted

        arr = ordered.to_numpy(dtype=np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan

        if self.log1p_amount and "Amount" in self.feature_columns:
            amt_idx = self.feature_columns.index("Amount")
            amt_vals = arr[:, amt_idx]
            # Preserve NaN for imputer while safely compressing non-negative amounts
            valid_mask = ~np.isnan(amt_vals)
            arr[valid_mask, amt_idx] = np.log1p(np.clip(amt_vals[valid_mask], a_min=0.0, a_max=None))

        return arr

    def fit(self, df: pd.DataFrame) -> "TransactionPreprocessor":
        """Fit imputer and scaler strictly on training features (never target labels)."""
        arr = self._prepare_frame(df)
        imputed = self.imputer.fit_transform(arr)
        self.scaler.fit(imputed)
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform features using previously fitted imputer and scaler."""
        if not self.is_fitted:
            raise RuntimeError("TransactionPreprocessor must be fitted before calling transform().")
        arr = self._prepare_frame(df)
        imputed = self.imputer.transform(arr)
        scaled = self.scaler.transform(imputed)
        return scaled.astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit on df and return transformed float32 array."""
        return self.fit(df).transform(df)

    def inverse_transform(self, scaled_arr: np.ndarray) -> np.ndarray:
        """Map scaled reconstruction outputs back to original feature scale."""
        if not self.is_fitted:
            raise RuntimeError("TransactionPreprocessor must be fitted before inverse_transform().")
        unscaled = self.scaler.inverse_transform(scaled_arr)
        if self.log1p_amount and "Amount" in self.feature_columns:
            amt_idx = self.feature_columns.index("Amount")
            unscaled[:, amt_idx] = np.expm1(np.clip(unscaled[:, amt_idx], a_min=0.0, a_max=20.0))
        return unscaled

    def save(self, path: str | Path) -> Path:
        """Persist fitted preprocessor artifact using joblib."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted TransactionPreprocessor.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "TransactionPreprocessor":
        """Load fitted preprocessor artifact from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {in_path}")
        obj = joblib.load(in_path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected TransactionPreprocessor in {in_path}, got {type(obj)}")
        return obj


def split_normal_dev_and_test(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = CREDITCARD_FEATURE_COLUMNS,
    target_column: str = CREDITCARD_TARGET_COLUMN,
    deduplicate: bool = True,
    test_ratio: float = 0.20,
    val_ratio_of_normal: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Split dataset into normal-only Train/Val sets and an isolated labeled Test set.

    Returns:
        X_train_df, X_val_df, X_test_df, y_test, metadata_dict
    """
    raw_rows = len(df)
    working_df = df.copy()
    duplicates_removed = 0
    if deduplicate:
        working_df = working_df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = raw_rows - len(working_df)

    # 1. Isolate stratified held-out Test set first (preserves real-world fraud ratio)
    dev_df, test_df = train_test_split(
        working_df,
        test_size=test_ratio,
        stratify=working_df[target_column],
        random_state=random_seed,
    )

    # 2. Curate normal-only dev pool: remove known fraud records, then drop target column
    dev_fraud_excluded = int((dev_df[target_column] == 1).sum())
    normal_dev_df = dev_df.loc[dev_df[target_column] == 0, list(feature_columns)].reset_index(drop=True)

    # 3. Split normal-only development data into Train and Validation
    train_df, val_df = train_test_split(
        normal_dev_df,
        test_size=val_ratio_of_normal,
        random_state=random_seed,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    X_test_df = test_df.loc[:, list(feature_columns)].reset_index(drop=True)
    y_test = test_df[target_column].astype(int).reset_index(drop=True)

    metadata: Dict[str, Any] = {
        "methodology": "normal_only_train_curated",
        "raw_rows": int(raw_rows),
        "deduplicated": bool(deduplicate),
        "duplicates_removed": int(duplicates_removed),
        "post_dedup_rows": int(len(working_df)),
        "dev_fraud_excluded_from_training": dev_fraud_excluded,
        "train_rows_normal_only": int(len(train_df)),
        "val_rows_normal_only": int(len(val_df)),
        "test_rows_total": int(len(X_test_df)),
        "test_normal_rows": int((y_test == 0).sum()),
        "test_fraud_rows": int((y_test == 1).sum()),
        "test_fraud_percentage": round(float((y_test == 1).mean() * 100.0), 4),
        "feature_count": len(feature_columns),
        "feature_columns": list(feature_columns),
        "random_seed": int(random_seed),
    }
    return train_df, val_df, X_test_df, y_test, metadata


def run_preprocessing_stage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute data splitting, fit preprocessor on Train only, and save processed artifacts."""
    primary_cfg = config["datasets"]["primary"]
    exp_cfg = config["experiment"]
    seed = int(config["project"]["random_seed"])

    df = load_dataset(primary_cfg["path"])
    val_report = validate_creditcard_dataframe(
        df,
        require_target=True,
        required_features=CREDITCARD_FEATURE_COLUMNS,
        target_column=primary_cfg["target_column"],
    )
    if not val_report.is_valid:
        raise ValueError(f"Dataset validation failed: {val_report.errors}")

    train_df, val_df, test_df, y_test, split_meta = split_normal_dev_and_test(
        df=df,
        feature_columns=CREDITCARD_FEATURE_COLUMNS,
        target_column=primary_cfg["target_column"],
        deduplicate=bool(exp_cfg.get("deduplicate", True)),
        test_ratio=float(exp_cfg.get("test_ratio", 0.20)),
        val_ratio_of_normal=float(exp_cfg.get("val_ratio_of_normal", 0.15)),
        random_seed=seed,
    )

    preprocessor = TransactionPreprocessor(
        feature_columns=CREDITCARD_FEATURE_COLUMNS,
        scaler_type=str(exp_cfg.get("scaler", "standard")),
        log1p_amount=bool(exp_cfg.get("log1p_amount", True)),
    )
    X_train = preprocessor.fit_transform(train_df)
    X_val = preprocessor.transform(val_df)
    X_test = preprocessor.transform(test_df)

    processed_dir = Path(config["paths"]["processed_data_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    np.save(processed_dir / "X_train.npy", X_train)
    np.save(processed_dir / "X_val.npy", X_val)
    np.save(processed_dir / "X_test.npy", X_test)
    np.save(processed_dir / "y_test.npy", y_test.to_numpy(dtype=np.int64))

    # Save raw test transactions with synthetic TransactionID for inspection/dashboard
    test_export = test_df.copy()
    test_export.insert(0, "TransactionID", [f"TXN-{i:06d}" for i in range(len(test_export))])
    test_export["Class"] = y_test.to_numpy(dtype=np.int64)
    test_export.to_csv(processed_dir / "test_transactions_raw.csv", index=False)

    # Save raw val sample for reference if needed
    val_df.to_csv(processed_dir / "val_normal_raw.csv", index=False)

    prep_path = preprocessor.save(processed_dir / "preprocessor.joblib")
    split_meta["scaler"] = preprocessor.scaler_type
    split_meta["log1p_amount"] = preprocessor.log1p_amount
    split_meta["preprocessor_path"] = str(prep_path)

    summary_path = metrics_dir / "split_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)

    return split_meta
