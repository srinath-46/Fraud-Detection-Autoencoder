"""Unit tests for reconstruction error, thresholding, and anomaly detection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.detection.engine import (
    STATUS_INVESTIGATION,
    STATUS_NORMAL,
    STATUS_SUSPICIOUS,
    AnomalyDetectionEngine,
    analyze_validation_thresholds,
    classify_anomaly_status,
    compute_reconstruction_outputs,
    select_threshold_from_validation,
)
from src.models.autoencoder import TransactionAutoencoder, save_autoencoder_checkpoint
from src.preprocessing.pipeline import TransactionPreprocessor


def test_compute_reconstruction_errors_mse_and_mae() -> None:
    model = TransactionAutoencoder(input_dim=4, encoder_dims=[3], latent_dim=2, decoder_dims=[3])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    # Model outputs all zeros, so error on input x is mean(x^2) for MSE or mean(|x|) for MAE
    X = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 2.0]], dtype=np.float32)

    _, mse_total, mse_feat = compute_reconstruction_outputs(model, X, error_metric="mse")
    _, mae_total, mae_feat = compute_reconstruction_outputs(model, X, error_metric="mae")

    assert np.allclose(mse_total, [7.5, 1.0])
    assert np.allclose(mse_feat[0], [1.0, 4.0, 9.0, 16.0])
    assert np.allclose(mae_total, [2.5, 0.5])
    assert np.allclose(mae_feat[0], [1.0, 2.0, 3.0, 4.0])

    # Verify feature_scales normalization scales each feature's error independently
    scales = np.array([1.0, 2.0, 3.0, 4.0])
    _, scaled_mse, scaled_feat = compute_reconstruction_outputs(
        model, X, error_metric="mse", feature_scales=scales
    )
    assert np.allclose(scaled_feat[0], [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(scaled_mse[0], 2.5)


def test_threshold_selection_methods_on_validation_errors() -> None:
    val_errors = np.linspace(0.1, 1.0, 100)

    t_p99 = select_threshold_from_validation(val_errors, method="percentile", percentile=99.0)
    t_std = select_threshold_from_validation(val_errors, method="mean_std", std_multiplier=2.0)
    t_iqr = select_threshold_from_validation(val_errors, method="iqr", iqr_multiplier=1.5)
    analysis = analyze_validation_thresholds(val_errors)

    assert t_p99 == pytest.approx(np.percentile(val_errors, 99.0))
    assert t_std > np.mean(val_errors)
    assert t_iqr > analysis["summary_stats"]["q3"]
    assert "candidates" in analysis


def test_classify_anomaly_status_levels() -> None:
    assert classify_anomaly_status(0.4, threshold=0.5, investigation_multiplier=1.5) == STATUS_NORMAL
    assert classify_anomaly_status(0.6, threshold=0.5, investigation_multiplier=1.5) == STATUS_SUSPICIOUS
    assert classify_anomaly_status(0.8, threshold=0.5, investigation_multiplier=1.5) == STATUS_INVESTIGATION


def test_anomaly_detection_engine_predict_dataframe_and_top_features(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    train_data = {col: rng.normal(0.0, 1.0, size=40) for col in CREDITCARD_FEATURE_COLUMNS}
    train_data["Time"] = np.arange(40, dtype=float)
    train_data["Amount"] = np.abs(rng.normal(25.0, 5.0, size=40))
    train_df = pd.DataFrame(train_data)

    prep = TransactionPreprocessor()
    prep.fit(train_df)
    prep_path = prep.save(tmp_path / "prep.joblib")

    model = TransactionAutoencoder(input_dim=30, encoder_dims=[16], latent_dim=6, decoder_dims=[16])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    ckpt_path = save_autoencoder_checkpoint(model, tmp_path / "ae.pt")

    engine = AnomalyDetectionEngine.from_artifacts(
        checkpoint_path=ckpt_path,
        preprocessor_path=prep_path,
        threshold=2.0,
        error_metric="mse",
        investigation_multiplier=1.5,
    )

    test_df = train_df.iloc[:3].copy()
    test_df.insert(0, "TransactionID", ["TX-A", "TX-B", "TX-C"])
    # Spike V14 dramatically on TX-C to guarantee high reconstruction error and top feature V14
    test_df.loc[2, "V14"] = 25.0

    results_df, _, _ = engine.predict_dataframe(test_df)

    assert list(results_df["TransactionID"]) == ["TX-A", "TX-B", "TX-C"]
    assert results_df.loc[2, "status"] == STATUS_INVESTIGATION
    assert results_df.loc[2, "is_anomaly"] == 1
    assert results_df.loc[2, "top_contributing_features"].startswith("V14 (")
