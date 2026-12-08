"""Held-out test evaluation, threshold sensitivity analysis, and model comparison."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.detection.engine import (
    AnomalyDetectionEngine,
    compute_reconstruction_outputs,
)
from src.models.autoencoder import load_autoencoder_checkpoint
from src.models.comparison import load_sklearn_model, score_sklearn_anomaly_model
from src.preprocessing.pipeline import TransactionPreprocessor


DARK_BG = "#0B1220"
SURFACE_BG = "#111A2E"
GRID_COLOR = "#1E293B"
TEXT_LIGHT = "#E2E8F0"
BLUE = "#38BDF8"
CYAN = "#22D3EE"
AMBER = "#F59E0B"
RED = "#F43F5E"
EMERALD = "#10B981"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    inference_seconds: float,
    model_name: str,
) -> Dict[str, Any]:
    """Compute full anomaly/fraud detection metrics on held-out binary labels."""
    y_true_int = np.asarray(y_true, dtype=np.int64)
    y_pred_int = np.asarray(y_pred, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)

    cm = confusion_matrix(y_true_int, y_pred_int, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = float(precision_score(y_true_int, y_pred_int, zero_division=0))
    recall = float(recall_score(y_true_int, y_pred_int, zero_division=0))
    f1 = float(f1_score(y_true_int, y_pred_int, zero_division=0))
    acc = float(accuracy_score(y_true_int, y_pred_int))
    fpr = float(fp / max(fp + tn, 1))

    has_both_classes = len(np.unique(y_true_int)) > 1
    roc_auc = float(roc_auc_score(y_true_int, scores_arr)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_true_int, scores_arr)) if has_both_classes else 0.0

    total_frauds = tp + fn
    return {
        "model_name": model_name,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "total_known_frauds": int(total_frauds),
        "frauds_detected": tp,
        "accuracy": round(acc, 6),
        "precision": round(precision, 6),
        "recall_detection_rate": round(recall, 6),
        "f1_score": round(f1, 6),
        "false_positive_rate": round(fpr, 6),
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "inference_time_seconds": round(float(inference_seconds), 4),
    }


def evaluate_validation_threshold_candidates(
    y_test: np.ndarray,
    test_errors: np.ndarray,
    candidates: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Evaluate all validation-derived candidate thresholds on held-out test errors."""
    rows: List[Dict[str, Any]] = []
    for name, thresh in candidates.items():
        preds = (test_errors >= float(thresh)).astype(np.int64)
        m = compute_classification_metrics(
            y_true=y_test,
            y_pred=preds,
            scores=test_errors,
            inference_seconds=0.0,
            model_name=name,
        )
        m["threshold_name"] = name
        m["threshold_value"] = round(float(thresh), 6)
        rows.append(m)
    return rows


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE_BG)
    ax.set_title(title, color=TEXT_LIGHT, fontsize=11, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_LIGHT)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_LIGHT)
    ax.tick_params(colors=TEXT_LIGHT)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.55)


def generate_evaluation_figures(
    y_test: np.ndarray,
    model_metrics: List[Dict[str, Any]],
    model_scores: Dict[str, np.ndarray],
    ae_errors: np.ndarray,
    ae_threshold: float,
    threshold_rows: List[Dict[str, Any]],
    figures_dir: Path,
) -> List[Path]:
    """Create evaluation visualizations for held-out test metrics and model comparisons."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    # 1. Confusion Matrices (3-panel)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.patch.set_facecolor(DARK_BG)
    for ax, m in zip(axes, model_metrics):
        name = m["model_name"]
        cm = np.array(
            [
                [m["true_negatives"], m["false_positives"]],
                [m["false_negatives"], m["true_positives"]],
            ]
        )
        ax.set_facecolor(SURFACE_BG)
        im = ax.imshow(np.log1p(cm), cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Anomaly"], color=TEXT_LIGHT)
        ax.set_yticklabels(["Actual Normal", "Actual Fraud"], color=TEXT_LIGHT)
        ax.set_title(f"{name}\nTP={m['true_positives']}/{m['total_known_frauds']} | FP={m['false_positives']:,}", color=TEXT_LIGHT, fontsize=10, fontweight="bold")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color="#FFFFFF", fontweight="bold", fontsize=11)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        _ = im
    fig.tight_layout()
    p1 = figures_dir / "eval_confusion_matrices.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.patch.set_facecolor(DARK_BG)
    colors = [CYAN, BLUE, AMBER]
    for (name, scores), col in zip(model_scores.items(), colors):
        fpr_arr, tpr_arr, _ = roc_curve(y_test, scores)
        auc_val = roc_auc_score(y_test, scores)
        ax.plot(fpr_arr, tpr_arr, color=col, linewidth=2.0, label=f"{name} (ROC-AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748B", linestyle="--", label="Random Baseline (0.50)")
    _style_ax(ax, "ROC Curves — Held-Out Test Set", "False Positive Rate", "True Positive Rate (Recall)")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    p2 = figures_dir / "eval_roc_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7.5, 5))
    fig.patch.set_facecolor(DARK_BG)
    for (name, scores), col in zip(model_scores.items(), colors):
        prec_arr, rec_arr, _ = precision_recall_curve(y_test, scores)
        ap_val = average_precision_score(y_test, scores)
        ax.plot(rec_arr, prec_arr, color=col, linewidth=2.0, label=f"{name} (PR-AUC = {ap_val:.4f})")
    prevalence = float(np.mean(y_test))
    ax.axhline(prevalence, color="#64748B", linestyle="--", label=f"No-Skill Prevalence ({prevalence:.4f})")
    _style_ax(ax, "Precision-Recall Curves — Held-Out Test Set", "Recall", "Precision")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    p3 = figures_dir / "eval_precision_recall_curves.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Reconstruction Error Distribution (Normal vs Fraud)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    fig.patch.set_facecolor(DARK_BG)
    norm_err = np.log10(np.clip(ae_errors[y_test == 0], 1e-6, None))
    fraud_err = np.log10(np.clip(ae_errors[y_test == 1], 1e-6, None))
    ax.hist(norm_err, bins=70, density=True, alpha=0.55, color=BLUE, label="Normal (Class=0)")
    ax.hist(fraud_err, bins=40, density=True, alpha=0.70, color=RED, label="Known Fraud (Class=1)")
    ax.axvline(np.log10(ae_threshold), color=AMBER, linestyle="--", linewidth=2.0, label=f"Validation Threshold ({ae_threshold:.4f})")
    _style_ax(ax, "Autoencoder Reconstruction Error Distribution (log10 MSE)", "log10(MSE Reconstruction Error)", "Density")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    p4 = figures_dir / "eval_reconstruction_error_dist.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Threshold Sensitivity Chart
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.patch.set_facecolor(DARK_BG)
    labels = [r["threshold_name"] for r in threshold_rows]
    x = np.arange(len(labels))
    precs = [r["precision"] for r in threshold_rows]
    recs = [r["recall_detection_rate"] for r in threshold_rows]
    f1s = [r["f1_score"] for r in threshold_rows]
    w = 0.25
    ax.bar(x - w, precs, w, label="Precision", color=BLUE)
    ax.bar(x, recs, w, label="Recall (Detection Rate)", color=CYAN)
    ax.bar(x + w, f1s, w, label="F1-Score", color=EMERALD)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    _style_ax(ax, "Validation-Derived Threshold Sensitivity on Test Set", "Threshold Candidate", "Score")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    p5 = figures_dir / "eval_threshold_analysis.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Model Comparison Chart
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.patch.set_facecolor(DARK_BG)
    names = [m["model_name"] for m in model_metrics]
    x = np.arange(len(names))
    w = 0.2
    ax.bar(x - 1.5 * w, [m["precision"] for m in model_metrics], w, label="Precision", color=BLUE)
    ax.bar(x - 0.5 * w, [m["recall_detection_rate"] for m in model_metrics], w, label="Recall", color=CYAN)
    ax.bar(x + 0.5 * w, [m["f1_score"] for m in model_metrics], w, label="F1-Score", color=EMERALD)
    ax.bar(x + 1.5 * w, [m["pr_auc"] for m in model_metrics], w, label="PR-AUC", color=AMBER)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    _style_ax(ax, "Unsupervised Model Comparison (Held-Out Test Set)", "Model", "Metric Value")
    ax.legend(facecolor=DARK_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_LIGHT)
    fig.tight_layout()
    p6 = figures_dir / "eval_model_comparison.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved


def format_evaluation_markdown(summary: Dict[str, Any]) -> str:
    """Produce structured Markdown evaluation report with FP/FN and model trade-off analysis."""
    lines: List[str] = [
        "# Held-Out Evaluation & Model Comparison Report",
        "",
        f"- **Test Set Size:** `{summary['test_set']['total_rows']:,}` transactions "
        f"(Normal: `{summary['test_set']['normal_rows']:,}`, Fraud: `{summary['test_set']['fraud_rows']:,}`, "
        f"Prevalence: `{summary['test_set']['fraud_percentage']}%`)",
        f"- **Autoencoder Threshold (Validation-Derived):** `{summary['autoencoder_threshold']['selected_method']}` = "
        f"`{summary['autoencoder_threshold']['selected_threshold']}` (no test labels used for selection)",
        "",
        "## Model Comparison Table",
        "",
        "| Model | TP / Frauds | FP | FN | Precision | Recall | F1-Score | FPR | ROC-AUC | PR-AUC | Infer Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in summary["model_comparison"]:
        lines.append(
            f"| {m['model_name']} | {m['true_positives']}/{m['total_known_frauds']} | "
            f"{m['false_positives']:,} | {m['false_negatives']} | {m['precision']:.4f} | "
            f"{m['recall_detection_rate']:.4f} | {m['f1_score']:.4f} | {m['false_positive_rate']:.4f} | "
            f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['inference_time_seconds']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Validation-Derived Threshold Sensitivity (Autoencoder)",
            "",
            "| Threshold Candidate | Value | TP / Frauds | FP | Precision | Recall | F1-Score | FPR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for t in summary["threshold_analysis"]:
        lines.append(
            f"| {t['threshold_name']} | {t['threshold_value']:.6f} | "
            f"{t['true_positives']}/{t['total_known_frauds']} | {t['false_positives']:,} | "
            f"{t['precision']:.4f} | {t['recall_detection_rate']:.4f} | {t['f1_score']:.4f} | {t['false_positive_rate']:.4f} |"
        )

    ae = summary["model_comparison"][0]
    lines.extend(
        [
            "",
            "## False Positives & False Negatives Interpretation",
            f"- **False Positives ({ae['false_positives']:,} in Autoencoder):** Rare, legitimate transactions (e.g., unusual transaction amounts or atypical PCA combinations) whose reconstruction error exceeds the validation threshold. In operations, these are flagged as *Suspicious* or *Requires Investigation* for analyst triage rather than labelled definitively fraudulent.",
            f"- **False Negatives ({ae['false_negatives']} in Autoencoder):** Fraudulent transactions whose feature profile stays close enough to normal manifold patterns that reconstruction error remains below the chosen threshold. Lowering the threshold (e.g., 97.5th or 95th validation percentile) increases Recall at the cost of higher False Positives.",
            "",
            "## Model Trade-Offs",
            "- **PyTorch Autoencoder:** Captures nonlinear feature correlations across all 30 dimensions, scales linearly during training (`O(N)`), provides feature-level reconstruction error explanations, and supports fast batched inference.",
            "- **Isolation Forest:** Fast tree-ensemble isolation with low training time; less expressive on subtle nonlinear manifold deviations and lacks native feature-level reconstruction values.",
            "- **One-Class SVM:** Learns a kernel boundary around normal data, but RBF kernel training scales super-linearly (`O(N^2)`–`O(N^3)`), requiring subsampling (`25,000` rows) on large datasets and slower inference.",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation_stage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute evaluation on the isolated held-out test set and save reports and figures."""
    processed_dir = Path(config["paths"]["processed_data_dir"])
    models_dir = Path(config["paths"]["models_dir"])
    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    figures_dir = Path(config["paths"]["reports_figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_test = np.load(processed_dir / "X_test.npy")
    y_test = np.load(processed_dir / "y_test.npy")

    # Load Autoencoder & validation-derived threshold config
    ae_ckpt = Path(config["training"]["checkpoint_dir"]) / "best_autoencoder.pt"
    thresh_json = Path(config["training"]["checkpoint_dir"]) / "threshold_config.json"
    with thresh_json.open("r", encoding="utf-8") as f:
        thresh_cfg = json.load(f)

    ae_threshold = float(thresh_cfg["selected_threshold"])
    ae_metric = str(thresh_cfg["selected_error_metric"])
    inv_mult = float(thresh_cfg.get("investigation_multiplier", 1.5))
    raw_scales = thresh_cfg.get("feature_scales")
    feature_scales = np.asarray(raw_scales, dtype=np.float64) if raw_scales is not None else None

    ae_model, _ = load_autoencoder_checkpoint(ae_ckpt, device="cpu")
    preprocessor = TransactionPreprocessor.load(processed_dir / "preprocessor.joblib")

    ae_start = time.perf_counter()
    _, ae_errors, _ = compute_reconstruction_outputs(
        model=ae_model,
        X_scaled=X_test,
        error_metric=ae_metric,
        device="cpu",
        feature_scales=feature_scales,
    )
    ae_infer_sec = round(time.perf_counter() - ae_start, 4)
    ae_preds = (ae_errors >= ae_threshold).astype(np.int64)
    ae_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=ae_preds,
        scores=ae_errors,
        inference_seconds=ae_infer_sec,
        model_name="Autoencoder",
    )

    # Save scored test transactions table for Dashboard (without leaking Class into prediction)
    raw_test_df = pd.read_csv(processed_dir / "test_transactions_raw.csv")
    engine = AnomalyDetectionEngine(
        model=ae_model,
        preprocessor=preprocessor,
        threshold=ae_threshold,
        error_metric=ae_metric,
        investigation_multiplier=inv_mult,
        feature_scales=feature_scales,
    )
    scored_df, _, _ = engine.score_scaled_matrix(
        X_scaled=X_test,
        transaction_ids=raw_test_df["TransactionID"].tolist(),
        top_k_features=5,
    )
    scored_df.insert(1, "Amount", raw_test_df["Amount"].to_numpy())
    scored_df.insert(2, "Time", raw_test_df["Time"].to_numpy())
    scored_df["actual_class"] = y_test
    scored_df.to_csv(processed_dir / "test_scored_autoencoder.csv", index=False)

    # Evaluate Isolation Forest & One-Class SVM
    if_model = load_sklearn_model(models_dir / "isolation_forest" / "model.joblib")
    if_preds, if_scores, if_sec = score_sklearn_anomaly_model(if_model, X_test)
    if_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=if_preds,
        scores=if_scores,
        inference_seconds=if_sec,
        model_name="Isolation Forest",
    )

    svm_model = load_sklearn_model(models_dir / "one_class_svm" / "model.joblib")
    svm_preds, svm_scores, svm_sec = score_sklearn_anomaly_model(svm_model, X_test)
    svm_metrics = compute_classification_metrics(
        y_true=y_test,
        y_pred=svm_preds,
        scores=svm_scores,
        inference_seconds=svm_sec,
        model_name="One-Class SVM",
    )

    # Load training times if present
    train_times: Dict[str, float] = {}
    ae_hist_path = metrics_dir / "autoencoder_training_history.json"
    if ae_hist_path.exists():
        with ae_hist_path.open("r", encoding="utf-8") as f:
            train_times["Autoencoder"] = float(json.load(f).get("training_time_seconds", 0.0))
    comp_train_path = metrics_dir / "comparison_models_training.json"
    if comp_train_path.exists():
        with comp_train_path.open("r", encoding="utf-8") as f:
            comp_data = json.load(f)
            train_times["Isolation Forest"] = float(comp_data["isolation_forest"]["fit_time_seconds"])
            train_times["One-Class SVM"] = float(comp_data["one_class_svm"]["fit_time_seconds"])

    model_comparison = [ae_metrics, if_metrics, svm_metrics]
    for m in model_comparison:
        m["training_time_seconds"] = train_times.get(m["model_name"], 0.0)

    threshold_rows = evaluate_validation_threshold_candidates(
        y_test=y_test,
        test_errors=ae_errors,
        candidates=thresh_cfg["candidates"],
    )

    figures = generate_evaluation_figures(
        y_test=y_test,
        model_metrics=model_comparison,
        model_scores={
            "Autoencoder": ae_errors,
            "Isolation Forest": if_scores,
            "One-Class SVM": svm_scores,
        },
        ae_errors=ae_errors,
        ae_threshold=ae_threshold,
        threshold_rows=threshold_rows,
        figures_dir=figures_dir,
    )

    summary: Dict[str, Any] = {
        "test_set": {
            "total_rows": int(len(y_test)),
            "normal_rows": int((y_test == 0).sum()),
            "fraud_rows": int((y_test == 1).sum()),
            "fraud_percentage": round(float((y_test == 1).mean() * 100.0), 4),
        },
        "autoencoder_threshold": {
            "selected_method": thresh_cfg["selected_method"],
            "selected_error_metric": ae_metric,
            "selected_threshold": ae_threshold,
            "investigation_threshold": thresh_cfg["investigation_threshold"],
        },
        "model_comparison": model_comparison,
        "threshold_analysis": threshold_rows,
        "figures": [str(p) for p in figures],
        "scored_test_csv": str(processed_dir / "test_scored_autoencoder.csv"),
    }

    with (metrics_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    (Path("reports") / "evaluation_report.md").write_text(
        format_evaluation_markdown(summary), encoding="utf-8"
    )
    return summary
