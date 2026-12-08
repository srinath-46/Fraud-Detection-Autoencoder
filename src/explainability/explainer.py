"""Transaction-level explainability for Autoencoder reconstruction anomalies."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from src.detection.engine import (
    STATUS_NORMAL,
    classify_anomaly_status,
    compute_reconstruction_outputs,
)
from src.models.autoencoder import TransactionAutoencoder
from src.preprocessing.pipeline import TransactionPreprocessor


@dataclass
class TransactionExplanation:
    """Structured explanation for a single transaction's reconstruction behavior."""

    transaction_id: str
    reconstruction_error: float
    threshold: float
    anomaly_score: float
    status: str
    top_features: List[Dict[str, Any]]
    feature_breakdown: pd.DataFrame
    narrative: str


class TransactionExplainer:
    """Explains which features drove an Autoencoder reconstruction error.

    Note: Reconstruction differences measure deviation from learned normal patterns;
    they are non-causal statistical signals and do not prove fraudulent intent.
    """

    def __init__(
        self,
        model: TransactionAutoencoder,
        preprocessor: TransactionPreprocessor,
        threshold: float,
        error_metric: str = "mse",
        investigation_multiplier: float = 1.5,
        device: torch.device | str = "cpu",
        feature_scales: Optional[np.ndarray] = None,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.threshold = float(threshold)
        self.error_metric = error_metric.strip().lower()
        self.investigation_multiplier = float(investigation_multiplier)
        self.device = torch.device(device)
        self.feature_columns = list(preprocessor.feature_columns)
        self.feature_scales = (
            np.asarray(feature_scales, dtype=np.float64)
            if feature_scales is not None
            else None
        )

    def explain_transaction(
        self,
        row_df: pd.DataFrame,
        transaction_id: Optional[str] = None,
        top_k: int = 8,
    ) -> TransactionExplanation:
        """Produce full feature-level reconstruction explanation for a single transaction."""
        if len(row_df) != 1:
            raise ValueError(f"explain_transaction expects exactly 1 row, got {len(row_df)}.")

        tx_id = transaction_id or (
            str(row_df["TransactionID"].iloc[0])
            if "TransactionID" in row_df.columns
            else "TXN-SINGLE"
        )

        X_scaled = self.preprocessor.transform(row_df)
        recon_scaled, total_err_arr, per_feat_err_arr = compute_reconstruction_outputs(
            model=self.model,
            X_scaled=X_scaled,
            error_metric=self.error_metric,
            device=self.device,
            feature_scales=self.feature_scales,
        )

        # Map both scaled input (after imputation) and reconstructed output back to original scale
        orig_unscaled = self.preprocessor.inverse_transform(X_scaled)[0]
        recon_unscaled = self.preprocessor.inverse_transform(recon_scaled)[0]

        total_error = float(total_err_arr[0])
        per_feat_err = per_feat_err_arr[0]
        err_sum = max(float(per_feat_err.sum()), 1e-12)
        contrib_pct = (per_feat_err / err_sum) * 100.0

        abs_diff_orig = np.abs(orig_unscaled - recon_unscaled)
        abs_diff_scaled = np.abs(X_scaled[0] - recon_scaled[0])

        breakdown = pd.DataFrame(
            {
                "Feature": self.feature_columns,
                "Original Value": np.round(orig_unscaled, 6),
                "Reconstructed Value": np.round(recon_unscaled, 6),
                "Abs Difference": np.round(abs_diff_orig, 6),
                "Scaled Abs Diff": np.round(abs_diff_scaled, 6),
                "Reconstruction Error": np.round(per_feat_err, 6),
                "Contribution (%)": np.round(contrib_pct, 2),
            }
        ).sort_values("Contribution (%)", ascending=False, ignore_index=True)

        anomaly_score = total_error / max(self.threshold, 1e-12)
        status = classify_anomaly_status(
            total_error, self.threshold, self.investigation_multiplier
        )

        top_records = breakdown.head(top_k).to_dict(orient="records")
        top_summary = ", ".join(
            f"{rec['Feature']} ({rec['Contribution (%)']:.1f}%)" for rec in top_records[:3]
        )

        if status == STATUS_NORMAL:
            narrative = (
                f"Transaction {tx_id} closely aligns with normal baseline patterns "
                f"(reconstruction error {total_error:.4f} < threshold {self.threshold:.4f}; "
                f"anomaly score {anomaly_score:.2f}x). Largest minor deviations occurred in {top_summary}."
            )
        else:
            narrative = (
                f"Transaction {tx_id} is classified as '{status}' because its reconstruction error "
                f"({total_error:.4f}) exceeds the validation-derived threshold ({self.threshold:.4f}) "
                f"at {anomaly_score:.2f}x baseline limit. Primary statistical contributors to this "
                f"reconstruction discrepancy are {top_summary}. This highlights unusual feature "
                f"combinations relative to learned normal behavior for analyst review, and is not "
                f"definitive proof of fraud."
            )

        return TransactionExplanation(
            transaction_id=tx_id,
            reconstruction_error=round(total_error, 6),
            threshold=round(self.threshold, 6),
            anomaly_score=round(anomaly_score, 4),
            status=status,
            top_features=top_records,
            feature_breakdown=breakdown,
            narrative=narrative,
        )
