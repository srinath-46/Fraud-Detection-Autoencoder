"""CLI entrypoint for Fraud Detection Using Autoencoders."""

import argparse
import subprocess
import sys
from pathlib import Path


from src.data.eda import run_eda_stage
from src.detection.engine import calibrate_threshold_from_artifacts
from src.evaluation.evaluator import run_evaluation_stage
from src.models.comparison import run_comparison_models_training_stage
from src.preprocessing.pipeline import run_preprocessing_stage
from src.training.trainer import run_autoencoder_training_stage
from src.utils.config import load_config, set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unsupervised Financial Transaction Anomaly Detection (PyTorch Autoencoder)"
    )
    parser.add_argument(
        "--stage",
        choices=["eda", "preprocess", "train", "calibrate", "baselines", "evaluate", "dashboard"],
        default="dashboard",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}", file=sys.stderr)
        return 1

    config = load_config(config_path)
    set_global_seed(int(config["project"]["random_seed"]))

    if args.stage == "eda":
        result = run_eda_stage(config)
        print(f"EDA JSON saved to: {result['json_report']}")
        print(f"EDA Markdown saved to: {result['markdown_report']}")
        for fig in result["figures"]:
            print(f"Figure saved to: {fig}")
        return 0

    if args.stage == "preprocess":
        meta = run_preprocessing_stage(config)
        print(
            f"Preprocessing complete: Train={meta['train_rows_normal_only']:,}, "
            f"Val={meta['val_rows_normal_only']:,}, Test={meta['test_rows_total']:,} "
            f"(fraud in test={meta['test_fraud_rows']})"
        )
        print(f"Preprocessor saved to: {meta['preprocessor_path']}")
        return 0

    if args.stage == "train":
        summary = run_autoencoder_training_stage(config)
        print(
            f"Autoencoder training complete on {summary['device']}: "
            f"epochs={summary['epochs_ran']}, best_epoch={summary['best_epoch']}, "
            f"best_val_loss={summary['best_val_loss']:.6f}, "
            f"time={summary['training_time_seconds']}s"
        )
        print(f"Checkpoint saved to: {summary['checkpoint_path']}")
        print(f"Training curve saved to: {summary['training_curve_path']}")
        return 0

    if args.stage == "calibrate":
        analysis = calibrate_threshold_from_artifacts(config)
        print(
            f"Validation threshold calibrated ({analysis['selected_method']} / "
            f"{analysis['selected_error_metric']}): "
            f"threshold={analysis['selected_threshold']:.6f}, "
            f"investigation_threshold={analysis['investigation_threshold']:.6f}"
        )
        print(f"Candidates: {analysis['candidates']}")
        return 0

    if args.stage == "baselines":
        summary = run_comparison_models_training_stage(config)
        if_m = summary["isolation_forest"]
        svm_m = summary["one_class_svm"]
        print(
            f"Isolation Forest trained on {if_m['train_samples']:,} normal rows in {if_m['fit_time_seconds']}s "
            f"-> {if_m['model_path']}"
        )
        print(
            f"One-Class SVM trained on {svm_m['train_samples_used']:,} normal rows in {svm_m['fit_time_seconds']}s "
            f"(subsampled={svm_m['subsampled']}) -> {svm_m['model_path']}"
        )
        return 0

    if args.stage == "evaluate":
        summary = run_evaluation_stage(config)
        for m in summary["model_comparison"]:
            print(
                f"{m['model_name']}: TP={m['true_positives']}/{m['total_known_frauds']}, "
                f"FP={m['false_positives']:,}, Prec={m['precision']:.4f}, "
                f"Rec={m['recall_detection_rate']:.4f}, F1={m['f1_score']:.4f}, "
                f"ROC-AUC={m['roc_auc']:.4f}, PR-AUC={m['pr_auc']:.4f}"
            )
        print("Evaluation report saved to: reports/evaluation_report.md")
        return 0

    if args.stage == "dashboard":
        app_path = Path("dashboard") / "app.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
        return subprocess.call(cmd)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
