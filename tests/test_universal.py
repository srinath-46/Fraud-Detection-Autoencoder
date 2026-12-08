"""Unit tests for universal any-schema unsupervised feature extraction and adaptive scoring."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.universal import (
    detect_label_column,
    extract_universal_numeric_features,
    run_universal_unsupervised_pipeline,
)


def test_detect_label_column_and_universal_feature_extraction() -> None:
    df = pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2, 3],
            "trans_date_trans_time": [
                "2020-06-21 12:14:00",
                "2020-06-21 18:30:00",
                "2020-06-22 02:10:00",
                "2020-06-22 09:45:00",
            ],
            "category": ["grocery", "gas", "grocery", "shopping"],
            "amt": [25.0, 42.0, 950.0, 18.0],
            "lat": [40.7, 40.7, 40.7, 40.7],
            "long": [-74.0, -74.0, -74.0, -74.0],
            "merch_lat": [40.71, 40.72, 42.5, 40.70],
            "merch_long": [-74.01, -74.02, -71.0, -74.01],
            "zip": [10001, 10001, 10001, 10001],
            "unix_time": [1592741640, 1592764200, 1592791800, 1592819100],
            "is_fraud": [0, 0, 1, 0],
        }
    )

    label_col = detect_label_column(df)
    assert label_col == "is_fraud"

    feat_df, cols = extract_universal_numeric_features(df, exclude_columns=[label_col])
    assert "is_fraud" not in cols
    assert "Unnamed: 0" not in cols
    assert "geo_distance_log1p" in cols
    assert "amt_vs_category_z" in cols
    assert "trans_date_trans_time_hour_sin" in cols
    assert "lat" not in cols  # residence coords dropped once geo_distance computed
    assert "unix_time" not in cols


def test_universal_pipeline_trains_unsupervised_and_scores_anomalies() -> None:
    rng = np.random.default_rng(42)
    n_norm = 120
    n_anom = 8
    df = pd.DataFrame(
        {
            "trans_num": [f"T-{i:04d}" for i in range(n_norm + n_anom)],
            "trans_date_trans_time": pd.date_range("2020-06-01", periods=n_norm + n_anom, freq="h").astype(str),
            "category": rng.choice(["grocery", "gas", "food"], size=n_norm + n_anom),
            "amt": np.concatenate(
                [rng.uniform(10.0, 80.0, size=n_norm), rng.uniform(1500.0, 3000.0, size=n_anom)]
            ),
            "metric_a": np.concatenate([rng.normal(0.0, 1.0, size=n_norm), rng.normal(7.0, 1.0, size=n_anom)]),
            "is_fraud": [0] * n_norm + [1] * n_anom,
        }
    )

    res = run_universal_unsupervised_pipeline(df, epochs=15, batch_size=32, random_seed=42)
    scored = res["scored_df"]

    assert len(scored) == n_norm + n_anom
    assert res["meta"]["labels_used_in_training"] is False
    assert res["eval_metrics"] is not None
    assert res["eval_metrics"]["roc_auc"] > 0.85

    # Verify explainer runs cleanly on an extracted row
    row_exp = res["explainer"].explain_transaction(res["feat_df"].iloc[[n_norm]], transaction_id=scored.loc[n_norm, "TransactionID"])
    assert row_exp.feature_breakdown["Contribution (%)"].sum() == pytest.approx(100.0, abs=0.2)
