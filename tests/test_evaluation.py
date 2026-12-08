"""Unit tests for held-out evaluation and comparison metrics."""

import numpy as np
import pytest

from src.evaluation.evaluator import (
    compute_classification_metrics,
    evaluate_validation_threshold_candidates,
)


def test_compute_classification_metrics_exact_counts() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.9, 0.4])

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        scores=scores,
        inference_seconds=0.05,
        model_name="TestModel",
    )

    assert metrics["true_negatives"] == 3
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_positives"] == 1
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall_detection_rate"] == pytest.approx(0.5)
    assert metrics["f1_score"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.25)
    assert metrics["roc_auc"] > 0.7
    assert metrics["pr_auc"] > 0.5


def test_evaluate_validation_threshold_candidates_returns_all_entries() -> None:
    y_test = np.array([0, 0, 0, 1, 1])
    errors = np.array([0.1, 0.2, 0.4, 0.6, 1.2])
    candidates = {"low": 0.3, "high": 0.8}

    rows = evaluate_validation_threshold_candidates(y_test, errors, candidates)
    assert len(rows) == 2
    assert rows[0]["threshold_name"] == "low"
    assert rows[0]["true_positives"] == 2
    assert rows[1]["threshold_name"] == "high"
    assert rows[1]["true_positives"] == 1
