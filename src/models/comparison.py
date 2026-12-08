"""Unsupervised comparison models: Isolation Forest and One-Class SVM."""

import json
from pathlib import Path
import time
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


def train_isolation_forest(
    X_train: np.ndarray,
    n_estimators: int = 200,
    contamination: float = 0.005,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[IsolationForest, Dict[str, Any]]:
    """Fit Isolation Forest strictly on normal-only training features."""
    start = time.perf_counter()
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    model.fit(X_train)
    fit_seconds = round(time.perf_counter() - start, 3)

    meta = {
        "model_name": "Isolation Forest",
        "train_samples": int(len(X_train)),
        "n_estimators": int(n_estimators),
        "contamination": float(contamination),
        "random_state": int(random_state),
        "fit_time_seconds": fit_seconds,
    }
    return model, meta


def train_one_class_svm(
    X_train: np.ndarray,
    kernel: str = "rbf",
    nu: float = 0.01,
    gamma: str = "scale",
    max_train_samples: int = 25000,
    random_state: int = 42,
) -> Tuple[OneClassSVM, Dict[str, Any]]:
    """Fit One-Class SVM strictly on normal-only training features.

    Because kernel SVM training scales super-linearly with sample count,
    deterministically subsamples X_train if it exceeds max_train_samples.
    """
    rng = np.random.default_rng(random_state)
    n_total = len(X_train)
    if max_train_samples > 0 and n_total > max_train_samples:
        idx = rng.choice(n_total, size=max_train_samples, replace=False)
        X_fit = X_train[idx]
        subsampled = True
    else:
        X_fit = X_train
        subsampled = False

    start = time.perf_counter()
    model = OneClassSVM(kernel=kernel, nu=nu, gamma=gamma)
    model.fit(X_fit)
    fit_seconds = round(time.perf_counter() - start, 3)

    meta = {
        "model_name": "One-Class SVM",
        "total_available_train_samples": int(n_total),
        "train_samples_used": int(len(X_fit)),
        "subsampled": bool(subsampled),
        "kernel": str(kernel),
        "nu": float(nu),
        "gamma": str(gamma),
        "random_state": int(random_state),
        "fit_time_seconds": fit_seconds,
    }
    return model, meta


def score_sklearn_anomaly_model(
    model: IsolationForest | OneClassSVM,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return (binary_predictions, continuous_anomaly_scores, inference_seconds).

    Sklearn returns +1 for inliers and -1 for outliers; we map to 0=Normal, 1=Anomaly,
    and negate decision_function so higher score always means more anomalous.
    """
    start = time.perf_counter()
    raw_preds = model.predict(X)
    raw_scores = -model.decision_function(X)
    infer_seconds = round(time.perf_counter() - start, 4)

    binary_preds = np.where(raw_preds == -1, 1, 0).astype(np.int64)
    return binary_preds, raw_scores.astype(np.float64), infer_seconds


def save_sklearn_model(model: Any, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    return out


def load_sklearn_model(path: str | Path) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model artifact not found: {p}")
    return joblib.load(p)


def run_comparison_models_training_stage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Train and persist Isolation Forest and One-Class SVM on X_train.npy."""
    processed_dir = Path(config["paths"]["processed_data_dir"])
    x_train_path = processed_dir / "X_train.npy"
    if not x_train_path.exists():
        raise FileNotFoundError("X_train.npy not found. Run `--stage preprocess` first.")

    X_train = np.load(x_train_path)
    seed = int(config["project"]["random_seed"])
    comp_cfg = config["comparison_models"]
    models_dir = Path(config["paths"]["models_dir"])

    # 1. Isolation Forest
    if_cfg = comp_cfg["isolation_forest"]
    if_model, if_meta = train_isolation_forest(
        X_train=X_train,
        n_estimators=int(if_cfg["n_estimators"]),
        contamination=float(if_cfg["contamination"]),
        random_state=int(if_cfg.get("random_state", seed)),
        n_jobs=int(if_cfg.get("n_jobs", -1)),
    )
    if_path = save_sklearn_model(if_model, models_dir / "isolation_forest" / "model.joblib")
    if_meta["model_path"] = str(if_path)

    # 2. One-Class SVM
    svm_cfg = comp_cfg["one_class_svm"]
    svm_model, svm_meta = train_one_class_svm(
        X_train=X_train,
        kernel=str(svm_cfg["kernel"]),
        nu=float(svm_cfg["nu"]),
        gamma=str(svm_cfg["gamma"]),
        max_train_samples=int(svm_cfg.get("max_train_samples", 25000)),
        random_state=seed,
    )
    svm_path = save_sklearn_model(svm_model, models_dir / "one_class_svm" / "model.joblib")
    svm_meta["model_path"] = str(svm_path)

    summary = {"isolation_forest": if_meta, "one_class_svm": svm_meta}
    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with (metrics_dir / "comparison_models_training.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
