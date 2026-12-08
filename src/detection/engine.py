"""Reconstruction error and validation-derived threshold anomaly detection engine."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.models.autoencoder import TransactionAutoencoder, load_autoencoder_checkpoint
from src.preprocessing.pipeline import TransactionPreprocessor


STATUS_NORMAL = "Normal"
STATUS_SUSPICIOUS = "Suspicious"
STATUS_INVESTIGATION = "Requires Investigation"


def compute_reconstruction_outputs(
    model: TransactionAutoencoder,
    X_scaled: np.ndarray,
    error_metric: str = "mse",
    batch_size: int = 2048,
    device: torch.device | str = "cpu",
    feature_scales: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Autoencoder inference and compute per-transaction and per-feature errors.

    When `feature_scales` (mean normal validation error per feature) is provided,
    per-feature errors are normalized by `feature_scales` so anomalies on tight
    features are weighted fairly alongside noisier dimensions.
    """
    metric = error_metric.strip().lower()
    if metric not in {"mse", "mae"}:
        raise ValueError(f"Unsupported error_metric '{error_metric}'. Use 'mse' or 'mae'.")

    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    n_samples = len(X_scaled)
    if n_samples == 0:
        raise ValueError("Input array X_scaled is empty.")

    recon_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch_np = X_scaled[start : start + batch_size]
            batch_t = torch.tensor(batch_np, dtype=torch.float32, device=dev)
            recon_t = model(batch_t)
            recon_chunks.append(recon_t.cpu().numpy())

    reconstructed_scaled = np.vstack(recon_chunks).astype(np.float32)
    diff = X_scaled.astype(np.float64) - reconstructed_scaled.astype(np.float64)

    if metric == "mse":
        per_feature_errors = diff ** 2
    else:
        per_feature_errors = np.abs(diff)

    if feature_scales is not None:
        scales = np.maximum(np.asarray(feature_scales, dtype=np.float64), 1e-6)
        per_feature_errors = per_feature_errors / scales

    total_errors = per_feature_errors.mean(axis=1)
    return reconstructed_scaled, total_errors, per_feature_errors


def select_threshold_from_validation(
    val_errors: np.ndarray,
    method: str = "percentile",
    percentile: float = 99.0,
    std_multiplier: float = 3.0,
    iqr_multiplier: float = 3.0,
) -> float:
    """Derive anomaly threshold strictly from normal validation reconstruction errors."""
    if len(val_errors) == 0:
        raise ValueError("val_errors cannot be empty.")

    m = method.strip().lower()
    if m == "percentile":
        if not 0.0 < percentile < 100.0:
            raise ValueError(f"percentile must be in (0, 100), got {percentile}")
        return float(np.percentile(val_errors, percentile))

    if m == "mean_std":
        mean_val = float(np.mean(val_errors))
        std_val = float(np.std(val_errors))
        return float(mean_val + std_multiplier * std_val)

    if m == "iqr":
        q1 = float(np.percentile(val_errors, 25.0))
        q3 = float(np.percentile(val_errors, 75.0))
        iqr = q3 - q1
        return float(q3 + iqr_multiplier * iqr)

    raise ValueError(
        f"Unsupported threshold method '{method}'. Use 'percentile', 'mean_std', or 'iqr'."
    )


def analyze_validation_thresholds(val_errors: np.ndarray) -> Dict[str, Any]:
    """Compute candidate validation thresholds and summary stats (no fraud labels used)."""
    q1 = float(np.percentile(val_errors, 25.0))
    median = float(np.percentile(val_errors, 50.0))
    q3 = float(np.percentile(val_errors, 75.0))
    iqr = q3 - q1
    mean_val = float(np.mean(val_errors))
    std_val = float(np.std(val_errors))

    return {
        "val_sample_count": int(len(val_errors)),
        "summary_stats": {
            "mean": round(mean_val, 6),
            "std": round(std_val, 6),
            "min": round(float(np.min(val_errors)), 6),
            "q1": round(q1, 6),
            "median": round(median, 6),
            "q3": round(q3, 6),
            "iqr": round(iqr, 6),
            "max": round(float(np.max(val_errors)), 6),
        },
        "candidates": {
            "percentile_95": round(float(np.percentile(val_errors, 95.0)), 6),
            "percentile_97_5": round(float(np.percentile(val_errors, 97.5)), 6),
            "percentile_99": round(float(np.percentile(val_errors, 99.0)), 6),
            "percentile_99_5": round(float(np.percentile(val_errors, 99.5)), 6),
            "mean_plus_2std": round(mean_val + 2.0 * std_val, 6),
            "mean_plus_3std": round(mean_val + 3.0 * std_val, 6),
            "iqr_3x": round(q3 + 3.0 * iqr, 6),
        },
    }


def classify_anomaly_status(
    error: float,
    threshold: float,
    investigation_multiplier: float = 1.5,
) -> str:
    """Classify transaction status using clear non-diagnostic terminology."""
    if error < threshold:
        return STATUS_NORMAL
    if error < threshold * investigation_multiplier:
        return STATUS_SUSPICIOUS
    return STATUS_INVESTIGATION


class AnomalyDetectionEngine:
    """End-to-end Autoencoder anomaly scoring and classification engine."""

    def __init__(
        self,
        model: TransactionAutoencoder,
        preprocessor: TransactionPreprocessor,
        threshold: float,
        error_metric: str = "mse",
        investigation_multiplier: float = 1.5,
        feature_columns: Sequence[str] = CREDITCARD_FEATURE_COLUMNS,
        device: torch.device | str = "cpu",
        feature_scales: Optional[np.ndarray] = None,
    ) -> None:
        if threshold <= 0:
            raise ValueError(f"threshold must be positive, got {threshold}")
        self.model = model
        self.preprocessor = preprocessor
        self.threshold = float(threshold)
        self.error_metric = error_metric.strip().lower()
        self.investigation_multiplier = float(investigation_multiplier)
        self.feature_columns = list(feature_columns)
        self.device = torch.device(device)
        self.feature_scales = (
            np.asarray(feature_scales, dtype=np.float64)
            if feature_scales is not None
            else None
        )

    @classmethod
    def from_artifacts(
        cls,
        checkpoint_path: str | Path,
        preprocessor_path: str | Path,
        threshold: float,
        error_metric: str = "mse",
        investigation_multiplier: float = 1.5,
        device: torch.device | str = "cpu",
        feature_scales: Optional[np.ndarray] = None,
    ) -> "AnomalyDetectionEngine":
        model, _ = load_autoencoder_checkpoint(checkpoint_path, device=device)
        preprocessor = TransactionPreprocessor.load(preprocessor_path)
        return cls(
            model=model,
            preprocessor=preprocessor,
            threshold=threshold,
            error_metric=error_metric,
            investigation_multiplier=investigation_multiplier,
            feature_columns=preprocessor.feature_columns,
            device=device,
            feature_scales=feature_scales,
        )

    def score_scaled_matrix(
        self,
        X_scaled: np.ndarray,
        transaction_ids: Optional[Sequence[str]] = None,
        top_k_features: int = 5,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Score pre-scaled feature matrix and return results DataFrame + raw error arrays."""
        recon_scaled, total_errors, per_feature_errors = compute_reconstruction_outputs(
            model=self.model,
            X_scaled=X_scaled,
            error_metric=self.error_metric,
            device=self.device,
            feature_scales=self.feature_scales,
        )

        n_rows = len(total_errors)
        if transaction_ids is None:
            ids = [f"TXN-{i:06d}" for i in range(n_rows)]
        else:
            ids = list(transaction_ids)
            if len(ids) != n_rows:
                raise ValueError("Length of transaction_ids must match number of rows.")

        anomaly_scores = total_errors / max(self.threshold, 1e-12)
        statuses = [
            classify_anomaly_status(float(err), self.threshold, self.investigation_multiplier)
            for err in total_errors
        ]
        is_anomaly = (total_errors >= self.threshold).astype(int)

        # Top contributing features vectorized argsort descending
        top_k = min(top_k_features, len(self.feature_columns))
        top_indices = np.argsort(-per_feature_errors, axis=1)[:, :top_k]
        row_sums = np.maximum(per_feature_errors.sum(axis=1, keepdims=True), 1e-12)
        contrib_pct = (per_feature_errors / row_sums) * 100.0

        top_feature_strings: List[str] = []
        for i in range(n_rows):
            parts = [
                f"{self.feature_columns[idx]} ({contrib_pct[i, idx]:.1f}%)"
                for idx in top_indices[i]
            ]
            top_feature_strings.append(", ".join(parts))

        results_df = pd.DataFrame(
            {
                "TransactionID": ids,
                "reconstruction_error": np.round(total_errors, 6),
                "threshold": round(self.threshold, 6),
                "anomaly_score": np.round(anomaly_scores, 4),
                "is_anomaly": is_anomaly,
                "status": statuses,
                "top_contributing_features": top_feature_strings,
            }
        )
        return results_df, recon_scaled, per_feature_errors

    def predict_dataframe(
        self,
        raw_df: pd.DataFrame,
        id_column: str = "TransactionID",
        top_k_features: int = 5,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Run end-to-end preprocessing and anomaly detection on raw transaction DataFrame."""
        if id_column in raw_df.columns:
            tx_ids = raw_df[id_column].astype(str).tolist()
        else:
            tx_ids = [f"TXN-{i:06d}" for i in range(len(raw_df))]

        X_scaled = self.preprocessor.transform(raw_df)
        results_df, recon_scaled, per_feature_errors = self.score_scaled_matrix(
            X_scaled=X_scaled,
            transaction_ids=tx_ids,
            top_k_features=top_k_features,
        )
        if "Amount" in raw_df.columns:
            results_df.insert(1, "Amount", raw_df["Amount"].to_numpy())
        if "Time" in raw_df.columns:
            results_df.insert(2, "Time", raw_df["Time"].to_numpy())
        return results_df, recon_scaled, per_feature_errors


def calibrate_threshold_from_artifacts(config: Dict[str, Any]) -> Dict[str, Any]:
    """Calibrate anomaly threshold strictly on normal validation errors and persist config."""
    processed_dir = Path(config["paths"]["processed_data_dir"])
    x_val_path = processed_dir / "X_val.npy"
    if not x_val_path.exists():
        raise FileNotFoundError("X_val.npy not found. Run `--stage preprocess` first.")

    ckpt_path = Path(config["training"]["checkpoint_dir"]) / "best_autoencoder.pt"
    model, _ = load_autoencoder_checkpoint(ckpt_path, device="cpu")
    X_val = np.load(x_val_path)

    det_cfg = config["detection"]
    error_metric = str(det_cfg.get("error_metric", "mse"))
    method = str(det_cfg.get("threshold_method", "percentile"))
    percentile = float(det_cfg.get("threshold_percentile", 99.0))
    std_mult = float(det_cfg.get("std_multiplier", 3.0))
    iqr_mult = float(det_cfg.get("iqr_multiplier", 3.0))
    inv_mult = float(det_cfg.get("investigation_multiplier", 1.5))
    normalize_by_val = bool(det_cfg.get("normalize_by_val_error", False))

    _, raw_val_errors, raw_val_per_feat = compute_reconstruction_outputs(
        model=model, X_scaled=X_val, error_metric=error_metric, device="cpu"
    )

    feature_scales: Optional[List[float]] = None
    if normalize_by_val:
        scales_arr = np.maximum(np.mean(raw_val_per_feat, axis=0), 0.05)
        feature_scales = [round(float(v), 6) for v in scales_arr]
        _, val_errors, _ = compute_reconstruction_outputs(
            model=model,
            X_scaled=X_val,
            error_metric=error_metric,
            device="cpu",
            feature_scales=scales_arr,
        )
    else:
        val_errors = raw_val_errors

    threshold = select_threshold_from_validation(
        val_errors=val_errors,
        method=method,
        percentile=percentile,
        std_multiplier=std_mult,
        iqr_multiplier=iqr_mult,
    )
    analysis = analyze_validation_thresholds(val_errors)
    analysis["selected_method"] = method
    analysis["selected_error_metric"] = error_metric
    analysis["normalize_by_val_error"] = normalize_by_val
    analysis["feature_scales"] = feature_scales
    analysis["selected_threshold"] = round(threshold, 6)
    analysis["investigation_multiplier"] = inv_mult
    analysis["investigation_threshold"] = round(threshold * inv_mult, 6)

    # Save threshold config next to Autoencoder checkpoint and in reports/metrics
    ckpt_dir = Path(config["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    threshold_file = ckpt_dir / "threshold_config.json"
    with threshold_file.open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    report_file = metrics_dir / "threshold_analysis.json"
    with report_file.open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    return analysis
