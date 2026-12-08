"""Unit tests for explainable anomaly detection."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.detection.engine import STATUS_INVESTIGATION, STATUS_NORMAL
from src.explainability.explainer import TransactionExplainer
from src.models.autoencoder import TransactionAutoencoder
from src.preprocessing.pipeline import TransactionPreprocessor


def _build_zero_recon_explainer() -> tuple[TransactionExplainer, pd.DataFrame]:
    rng = np.random.default_rng(99)
    data = {col: rng.normal(0.0, 1.0, size=40) for col in CREDITCARD_FEATURE_COLUMNS}
    data["Time"] = np.arange(40, dtype=float)
    data["Amount"] = np.abs(rng.normal(30.0, 5.0, size=40))
    train_df = pd.DataFrame(data)

    prep = TransactionPreprocessor()
    prep.fit(train_df)

    model = TransactionAutoencoder(input_dim=30, encoder_dims=[16], latent_dim=6, decoder_dims=[16])
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

    explainer = TransactionExplainer(
        model=model,
        preprocessor=prep,
        threshold=1.5,
        error_metric="mse",
        investigation_multiplier=1.5,
    )
    return explainer, train_df


def test_explain_transaction_ranks_spiked_feature_first() -> None:
    explainer, train_df = _build_zero_recon_explainer()
    row = train_df.iloc[[0]].copy()
    row["TransactionID"] = "TXN-SPIKE"
    row["V12"] = 30.0

    exp = explainer.explain_transaction(row)

    assert exp.transaction_id == "TXN-SPIKE"
    assert exp.status == STATUS_INVESTIGATION
    assert exp.feature_breakdown.iloc[0]["Feature"] == "V12"
    assert exp.feature_breakdown["Contribution (%)"].sum() == pytest.approx(100.0, abs=0.2)
    assert "Original Value" in exp.feature_breakdown.columns
    assert "Reconstructed Value" in exp.feature_breakdown.columns
    assert "Abs Difference" in exp.feature_breakdown.columns
    assert "not definitive proof of fraud" in exp.narrative


def test_explain_transaction_normal_narrative() -> None:
    explainer, train_df = _build_zero_recon_explainer()
    # Set row equal to preprocessor medians/means so scaled vector is ~0 -> near-zero error
    row = pd.DataFrame([{col: float(train_df[col].median()) for col in CREDITCARD_FEATURE_COLUMNS}])
    exp = explainer.explain_transaction(row, transaction_id="TXN-NORM")

    assert exp.status == STATUS_NORMAL
    assert exp.reconstruction_error < exp.threshold
    assert "closely aligns with normal baseline patterns" in exp.narrative
