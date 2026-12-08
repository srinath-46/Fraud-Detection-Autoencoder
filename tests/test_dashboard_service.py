"""Unit tests for dashboard data service and CSV upload validation/inference."""

import numpy as np
import pandas as pd
import pytest
import torch

from dashboard.components.data_service import validate_and_score_uploaded_csv
from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.detection.engine import AnomalyDetectionEngine
from src.models.autoencoder import TransactionAutoencoder
from src.preprocessing.pipeline import TransactionPreprocessor


def _build_test_engine() -> tuple[AnomalyDetectionEngine, pd.DataFrame]:
    rng = np.random.default_rng(11)
    data = {col: rng.normal(0.0, 1.0, size=30) for col in CREDITCARD_FEATURE_COLUMNS}
    data["Time"] = np.arange(30, dtype=float)
    data["Amount"] = np.abs(rng.normal(40.0, 10.0, size=30))
    train_df = pd.DataFrame(data)

    prep = TransactionPreprocessor()
    prep.fit(train_df)

    model = TransactionAutoencoder(input_dim=30, encoder_dims=[16], latent_dim=6, decoder_dims=[16])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    engine = AnomalyDetectionEngine(
        model=model,
        preprocessor=prep,
        threshold=1.5,
        error_metric="mse",
        investigation_multiplier=1.5,
    )
    return engine, train_df


def test_csv_upload_scores_unlabeled_data_with_missing_values() -> None:
    engine, df = _build_test_engine()
    upload = df.iloc[:5].copy()
    upload.loc[0, "V4"] = np.nan  # should impute cleanly without crashing
    assert "Class" not in upload.columns

    scored, meta = validate_and_score_uploaded_csv(upload, engine)

    assert len(scored) == 5
    assert meta["rows_scored"] == 5
    assert meta["missing_cells_imputed"] == 1
    assert meta["labels_required"] is False
    assert set(scored.columns).issuperset(
        {"TransactionID", "Amount", "Time", "reconstruction_error", "anomaly_score", "status"}
    )


def test_csv_upload_rejects_missing_columns_and_invalid_strings() -> None:
    engine, df = _build_test_engine()

    with pytest.raises(ValueError, match="missing 1 required feature column"):
        validate_and_score_uploaded_csv(df.drop(columns=["V10"]), engine)

    bad = df.iloc[:3].copy()
    bad["V2"] = bad["V2"].astype(object)
    bad.loc[1, "V2"] = "not_a_float"
    with pytest.raises(ValueError, match="invalid non-numeric value"):
        validate_and_score_uploaded_csv(bad, engine)
