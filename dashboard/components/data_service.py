"""Artifact loading, CSV validation, and live inference helpers for the dashboard."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from src.data.loader import CREDITCARD_FEATURE_COLUMNS, validate_creditcard_dataframe
from src.detection.engine import AnomalyDetectionEngine
from src.explainability.explainer import TransactionExplainer
from src.models.autoencoder import load_autoencoder_checkpoint
from src.preprocessing.pipeline import TransactionPreprocessor
from src.utils.config import load_config


def load_json_artifact(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Artifact not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dashboard_bundle(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load precomputed evaluation metrics, scored test records, and live inference engine."""
    config = load_config(config_path)
    processed_dir = Path(config["paths"]["processed_data_dir"])
    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    ckpt_dir = Path(config["training"]["checkpoint_dir"])

    threshold_cfg = load_json_artifact(ckpt_dir / "threshold_config.json")
    eval_summary = load_json_artifact(metrics_dir / "evaluation_summary.json")
    train_history = load_json_artifact(metrics_dir / "autoencoder_training_history.json")
    split_summary = load_json_artifact(metrics_dir / "split_summary.json")

    scored_df = pd.read_csv(processed_dir / "test_scored_autoencoder.csv")
    raw_test_df = pd.read_csv(processed_dir / "test_transactions_raw.csv")

    model, _ = load_autoencoder_checkpoint(ckpt_dir / "best_autoencoder.pt", device="cpu")
    preprocessor = TransactionPreprocessor.load(processed_dir / "preprocessor.joblib")

    threshold = float(threshold_cfg["selected_threshold"])
    metric = str(threshold_cfg.get("selected_error_metric", "mse"))
    inv_mult = float(threshold_cfg.get("investigation_multiplier", 1.5))
    raw_scales = threshold_cfg.get("feature_scales")
    feature_scales = raw_scales if raw_scales is not None else None

    engine = AnomalyDetectionEngine(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        error_metric=metric,
        investigation_multiplier=inv_mult,
        feature_scales=feature_scales,
    )
    explainer = TransactionExplainer(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        error_metric=metric,
        investigation_multiplier=inv_mult,
        feature_scales=feature_scales,
    )

    return {
        "config": config,
        "threshold_cfg": threshold_cfg,
        "eval_summary": eval_summary,
        "train_history": train_history,
        "split_summary": split_summary,
        "scored_df": scored_df,
        "raw_test_df": raw_test_df,
        "engine": engine,
        "explainer": explainer,
    }


def validate_and_score_uploaded_csv(
    uploaded_df: pd.DataFrame,
    engine: AnomalyDetectionEngine,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate an uploaded CSV (without requiring fraud labels) and run Autoencoder inference.

    Handles missing columns, non-numeric corruption, and missing numeric cells gracefully.
    """
    if uploaded_df.empty:
        raise ValueError("Uploaded CSV contains zero rows.")

    missing_required = [col for col in CREDITCARD_FEATURE_COLUMNS if col not in uploaded_df.columns]
    if missing_required:
        raise ValueError(
            f"Uploaded CSV is missing {len(missing_required)} required feature column(s): {missing_required}"
        )

    # Coerce feature columns safely and check for unrecoverable non-numeric values
    working_df = uploaded_df.copy()
    if "TransactionID" not in working_df.columns:
        working_df.insert(0, "TransactionID", [f"UPLOAD-{i:05d}" for i in range(len(working_df))])

    # Preserve optional Class column only for summary count if user happened to include it,
    # while never feeding it to the preprocessor or model.
    has_label_col = "Class" in working_df.columns
    features_frame = working_df.loc[:, CREDITCARD_FEATURE_COLUMNS].copy()
    coerced_nulls = 0
    for col in CREDITCARD_FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(features_frame[col]):
            converted = pd.to_numeric(features_frame[col], errors="coerce")
            invalid_mask = converted.isna() & features_frame[col].notna()
            if invalid_mask.any():
                raise ValueError(
                    f"Column '{col}' contains {int(invalid_mask.sum())} invalid non-numeric value(s)."
                )
            features_frame[col] = converted
        coerced_nulls += int(features_frame[col].isna().sum())

    # Validate inference schema (no target required)
    val_report = validate_creditcard_dataframe(features_frame, require_target=False)
    if not val_report.is_valid:
        raise ValueError(f"Schema validation failed: {'; '.join(val_report.errors)}")

    # Build clean inference DataFrame preserving TransactionID
    infer_input = features_frame.copy()
    infer_input.insert(0, "TransactionID", working_df["TransactionID"].astype(str).tolist())

    scored_df, _, _ = engine.predict_dataframe(infer_input, id_column="TransactionID", top_k_features=5)

    meta = {
        "rows_scored": int(len(scored_df)),
        "missing_cells_imputed": int(coerced_nulls),
        "labels_required": False,
        "labels_present_in_upload": bool(has_label_col),
        "normal_count": int((scored_df["status"] == "Normal").sum()),
        "suspicious_count": int((scored_df["status"] == "Suspicious").sum()),
        "investigation_count": int((scored_df["status"] == "Requires Investigation").sum()),
    }
    return scored_df, meta
