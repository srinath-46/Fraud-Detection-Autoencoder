"""Unit tests for Isolation Forest and One-Class SVM comparison models."""

from pathlib import Path

import numpy as np

from src.models.comparison import (
    load_sklearn_model,
    save_sklearn_model,
    score_sklearn_anomaly_model,
    train_isolation_forest,
    train_one_class_svm,
)


def test_isolation_forest_flags_outliers_and_roundtrips(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(200, 10)).astype(np.float32)
    X_test = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(10, 10)),
            np.full((2, 10), 12.0),  # clear anomalies
        ]
    ).astype(np.float32)

    model, meta = train_isolation_forest(X_train, n_estimators=50, contamination=0.01, random_state=42, n_jobs=1)
    assert meta["train_samples"] == 200

    preds, scores, infer_sec = score_sklearn_anomaly_model(model, X_test)
    assert preds.shape == (12,)
    assert scores.shape == (12,)
    assert infer_sec >= 0.0
    assert preds[-1] == 1 and preds[-2] == 1
    assert scores[-1] > scores[0]

    saved = save_sklearn_model(model, tmp_path / "if.joblib")
    reloaded = load_sklearn_model(saved)
    preds2, scores2, _ = score_sklearn_anomaly_model(reloaded, X_test)
    assert np.array_equal(preds, preds2)
    assert np.allclose(scores, scores2)


def test_one_class_svm_subsampling_and_scoring(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 1.0, size=(150, 10)).astype(np.float32)
    X_test = np.vstack(
        [
            rng.normal(0.0, 1.0, size=(8, 10)),
            np.full((2, 10), 10.0),
        ]
    ).astype(np.float32)

    model, meta = train_one_class_svm(
        X_train, kernel="rbf", nu=0.05, gamma="scale", max_train_samples=100, random_state=42
    )
    assert meta["subsampled"] is True
    assert meta["train_samples_used"] == 100

    preds, scores, _ = score_sklearn_anomaly_model(model, X_test)
    assert preds[-1] == 1 and preds[-2] == 1
    assert scores[-1] > np.median(scores[:8])

    saved = save_sklearn_model(model, tmp_path / "svm.joblib")
    reloaded = load_sklearn_model(saved)
    preds2, _, _ = score_sklearn_anomaly_model(reloaded, X_test)
    assert np.array_equal(preds, preds2)
