"""End-to-end integration tests for the complete fraud detection pipeline and dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components.data_service import validate_and_score_uploaded_csv
from src.data.loader import (
    CREDITCARD_FEATURE_COLUMNS,
    load_dataset,
    validate_creditcard_dataframe,
)
from src.detection.engine import (
    AnomalyDetectionEngine,
    compute_reconstruction_outputs,
    select_threshold_from_validation,
)
from src.evaluation.evaluator import compute_classification_metrics
from src.explainability.explainer import TransactionExplainer
from src.models.autoencoder import TransactionAutoencoder, load_autoencoder_checkpoint
from src.models.comparison import (
    score_sklearn_anomaly_model,
    train_isolation_forest,
    train_one_class_svm,
)
from src.preprocessing.pipeline import TransactionPreprocessor, split_normal_dev_and_test
from src.training.trainer import train_autoencoder
from src.utils.config import set_global_seed


@pytest.fixture
def synthetic_transaction_csv(tmp_path: Path) -> Path:
    """Create a realistic synthetic 31-column dataset with normal manifold + clear anomalies."""
    set_global_seed(42)
    rng = np.random.default_rng(42)
    n_normal = 300
    n_fraud = 15

    # Low-rank normal pattern so Autoencoder learns meaningful reconstruction
    latent = rng.normal(0.0, 1.0, size=(n_normal, 6))
    proj = rng.normal(0.0, 0.7, size=(6, 28))
    v_normal = latent @ proj + 0.08 * rng.normal(size=(n_normal, 28))

    # Anomalous fraud pattern orthogonal/shifted from normal manifold
    v_fraud = rng.normal(loc=5.5, scale=1.5, size=(n_fraud, 28))

    v_all = np.vstack([v_normal, v_fraud])
    rows = {f"V{i}": v_all[:, i - 1] for i in range(1, 29)}
    rows["Time"] = np.linspace(0.0, 86400.0, n_normal + n_fraud)
    rows["Amount"] = np.concatenate(
        [
            np.exp(rng.normal(3.0, 0.7, size=n_normal)),
            np.exp(rng.normal(6.0, 0.5, size=n_fraud)),
        ]
    )
    rows["Class"] = np.array([0] * n_normal + [1] * n_fraud, dtype=int)

    df = pd.DataFrame(rows)[CREDITCARD_FEATURE_COLUMNS + ["Class"]]
    csv_path = tmp_path / "synthetic_creditcard.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def test_full_end_to_end_ml_and_inference_pipeline(
    tmp_path: Path, synthetic_transaction_csv: Path
) -> None:
    # 1. Load & Validate
    df = load_dataset(synthetic_transaction_csv)
    val_report = validate_creditcard_dataframe(df, require_target=True)
    assert val_report.is_valid

    # 2. Curated Normal-Only Split & Leakage-Free Preprocessing
    train_df, val_df, test_df, y_test, split_meta = split_normal_dev_and_test(
        df=df, deduplicate=True, test_ratio=0.20, val_ratio_of_normal=0.20, random_seed=42
    )
    assert split_meta["test_fraud_rows"] == 3
    assert "Class" not in train_df.columns

    prep = TransactionPreprocessor(scaler_type="standard", log1p_amount=True)
    X_train = prep.fit_transform(train_df)
    X_val = prep.transform(val_df)
    X_test = prep.transform(test_df)
    prep_path = prep.save(tmp_path / "preprocessor.joblib")

    # 3. Train Autoencoder strictly on normal data & reload checkpoint
    ae = TransactionAutoencoder(input_dim=30, encoder_dims=[20, 12], latent_dim=6, decoder_dims=[12, 20])
    ckpt_path = tmp_path / "ae.pt"
    _, train_summary = train_autoencoder(
        model=ae,
        X_train=X_train,
        X_val=X_val,
        epochs=18,
        batch_size=32,
        learning_rate=0.01,
        early_stopping_patience=6,
        checkpoint_path=ckpt_path,
        device="cpu",
    )
    assert train_summary["best_val_loss"] > 0.0
    loaded_ae, _ = load_autoencoder_checkpoint(ckpt_path, device="cpu")

    # 4. Calibrate threshold strictly from normal validation errors
    _, val_errors, _ = compute_reconstruction_outputs(loaded_ae, X_val, error_metric="mse")
    threshold = select_threshold_from_validation(val_errors, method="percentile", percentile=95.0)
    assert threshold > 0.0

    # 5. Train comparison models on normal-only X_train
    if_model, _ = train_isolation_forest(X_train, n_estimators=50, contamination=0.05, random_state=42, n_jobs=1)
    svm_model, _ = train_one_class_svm(X_train, nu=0.05, max_train_samples=500, random_state=42)

    # 6. Evaluate all 3 models on isolated held-out test set
    _, ae_test_err, _ = compute_reconstruction_outputs(loaded_ae, X_test, error_metric="mse")
    ae_preds = (ae_test_err >= threshold).astype(int)
    ae_metrics = compute_classification_metrics(y_test.to_numpy(), ae_preds, ae_test_err, 0.01, "Autoencoder")

    if_preds, if_scores, _ = score_sklearn_anomaly_model(if_model, X_test)
    if_metrics = compute_classification_metrics(y_test.to_numpy(), if_preds, if_scores, 0.01, "Isolation Forest")

    svm_preds, svm_scores, _ = score_sklearn_anomaly_model(svm_model, X_test)
    svm_metrics = compute_classification_metrics(y_test.to_numpy(), svm_preds, svm_scores, 0.01, "One-Class SVM")

    assert ae_metrics["roc_auc"] > 0.90
    assert if_metrics["roc_auc"] > 0.85
    assert svm_metrics["roc_auc"] > 0.85

    # 7. Explainability + Label-Free CSV Upload Inference
    engine = AnomalyDetectionEngine.from_artifacts(ckpt_path, prep_path, threshold=threshold)
    explainer = TransactionExplainer(loaded_ae, TransactionPreprocessor.load(prep_path), threshold=threshold)

    unlabeled_upload = test_df.copy()
    unlabeled_upload.loc[0, "V5"] = np.nan  # verify missing value handling
    scored_upload, upload_meta = validate_and_score_uploaded_csv(unlabeled_upload, engine)
    assert upload_meta["rows_scored"] == len(test_df)
    assert upload_meta["missing_cells_imputed"] == 1
    assert upload_meta["labels_required"] is False

    top_idx = int(scored_upload["reconstruction_error"].idxmax())
    explanation = explainer.explain_transaction(
        unlabeled_upload.iloc[[top_idx]],
        transaction_id=str(scored_upload.loc[top_idx, "TransactionID"]),
    )
    assert explanation.status in {"Suspicious", "Requires Investigation"}
    assert explanation.feature_breakdown["Contribution (%)"].sum() == pytest.approx(100.0, abs=0.2)


def test_streamlit_dashboard_renders_all_workspaces_without_error() -> None:
    """Verify live Streamlit dashboard renders all 4 workspaces cleanly against trained artifacts."""
    project_root = Path(__file__).resolve().parent.parent
    if not (project_root / "models" / "autoencoder" / "best_autoencoder.pt").exists():
        pytest.skip("Trained artifacts not present in workspace.")

    at = AppTest.from_file(str(project_root / "dashboard" / "app.py"), default_timeout=30)
    for tab in [
        "Transactions",
        "Anomaly Explorer",
        "Model Benchmarks",
        "Score CSV",
    ]:
        at.run()
        at.sidebar.radio[0].set_value(tab).run()
        assert not at.exception, f"Dashboard raised exception on tab '{tab}': {at.exception}"
        assert len(at.subheader) > 0, f"Dashboard tab '{tab}' rendered blank subheaders"
