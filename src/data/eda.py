"""Exploratory Data Analysis (EDA) report and figure generation."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import (
    CREDITCARD_FEATURE_COLUMNS,
    FileMetadata,
    PAYSIM_COLUMNS,
    ValidationReport,
    inspect_file_metadata,
    load_dataset,
    validate_creditcard_dataframe,
    validate_generic_dataframe,
)


DARK_BG = "#0B1220"
SURFACE_BG = "#111A2E"
ACCENT_BLUE = "#38BDF8"
ACCENT_CYAN = "#22D3EE"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#F43F5E"
TEXT_LIGHT = "#E2E8F0"
GRID_COLOR = "#1E293B"


def _apply_financial_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": DARK_BG,
            "axes.facecolor": SURFACE_BG,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_LIGHT,
            "xtick.color": TEXT_LIGHT,
            "ytick.color": TEXT_LIGHT,
            "text.color": TEXT_LIGHT,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
        }
    )


def compute_eda_summary(
    df: pd.DataFrame,
    dataset_name: str,
    target_column: str,
    metadata: FileMetadata,
    validation: ValidationReport,
) -> Dict[str, Any]:
    """Compute structured EDA statistics for a transaction dataset."""
    class_counts = df[target_column].value_counts().sort_index().to_dict()
    total_rows = len(df)
    normal_count = int(class_counts.get(0, 0))
    fraud_count = int(class_counts.get(1, 0))
    fraud_pct = round((fraud_count / total_rows) * 100, 4) if total_rows else 0.0

    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}

    amount_col = "Amount" if "Amount" in df.columns else ("amount" if "amount" in df.columns else None)
    amount_stats: Dict[str, Any] = {}
    if amount_col:
        for label_val, label_name in [(0, "normal"), (1, "fraud")]:
            subset = df.loc[df[target_column] == label_val, amount_col]
            if not subset.empty:
                amount_stats[label_name] = {
                    "count": int(len(subset)),
                    "mean": round(float(subset.mean()), 4),
                    "median": round(float(subset.median()), 4),
                    "std": round(float(subset.std()), 4),
                    "min": round(float(subset.min()), 4),
                    "p95": round(float(subset.quantile(0.95)), 4),
                    "max": round(float(subset.max()), 4),
                }

    duplicate_by_class: Dict[str, int] = {}
    if validation.duplicate_rows > 0:
        dup_mask = df.duplicated()
        duplicate_by_class = {
            "normal_duplicates": int((dup_mask & (df[target_column] == 0)).sum()),
            "fraud_duplicates": int((dup_mask & (df[target_column] == 1)).sum()),
        }

    extra: Dict[str, Any] = {}
    if "type" in df.columns:
        type_ct = pd.crosstab(df["type"], df[target_column])
        extra["transaction_type_breakdown"] = {
            str(tx_type): {
                "total": int(row.sum()),
                "normal": int(row.get(0, 0)),
                "fraud": int(row.get(1, 0)),
            }
            for tx_type, row in type_ct.iterrows()
        }
    if "Time" in df.columns:
        extra["time_span_hours"] = round(float((df["Time"].max() - df["Time"].min()) / 3600.0), 2)
    if "step" in df.columns:
        extra["step_range"] = [int(df["step"].min()), int(df["step"].max())]

    return {
        "dataset_name": dataset_name,
        "file_metadata": {
            "path": str(metadata.path),
            "file_format": metadata.file_format,
            "compressed_size_mb": metadata.compressed_size_mb,
            "uncompressed_size_mb": metadata.uncompressed_size_mb,
            "archive_members": metadata.archive_members,
        },
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": dtypes_map,
        "target_column": target_column,
        "validation": asdict(validation),
        "class_distribution": {
            "normal_0": normal_count,
            "fraud_1": fraud_count,
            "fraud_percentage": fraud_pct,
            "imbalance_ratio": round(normal_count / max(fraud_count, 1), 2),
        },
        "duplicate_by_class": duplicate_by_class,
        "amount_stats": amount_stats,
        "extra": extra,
    }


def generate_creditcard_eda_figures(df: pd.DataFrame, figures_dir: Path) -> List[Path]:
    """Generate EDA visualizations for the primary Kaggle creditcard dataset."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_financial_dark_style()
    saved_paths: List[Path] = []

    # 1. Class Imbalance Bar Chart (Log Scale)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df["Class"].value_counts().sort_index()
    bars = ax.bar(["Normal (0)", "Fraud (1)"], [counts.get(0, 0), counts.get(1, 0)], color=[ACCENT_BLUE, ACCENT_RED], width=0.5)
    ax.set_yscale("log")
    ax.set_title("Credit Card Dataset — Class Distribution (Log Scale)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Transaction Count (log scale)")
    ax.grid(axis="y")
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height * 1.15, f"{int(height):,}", ha="center", va="bottom", fontsize=10)
    out1 = figures_dir / "eda_creditcard_class_distribution.png"
    fig.tight_layout()
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    saved_paths.append(out1)

    # 2. Transaction Amount Distribution (log1p)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    normal_amt = np.log1p(df.loc[df["Class"] == 0, "Amount"])
    fraud_amt = np.log1p(df.loc[df["Class"] == 1, "Amount"])
    ax.hist(normal_amt, bins=60, density=True, alpha=0.55, color=ACCENT_BLUE, label="Normal (Class=0)")
    ax.hist(fraud_amt, bins=40, density=True, alpha=0.65, color=ACCENT_RED, label="Fraud (Class=1)")
    ax.set_title("Transaction Amount Distribution (log1p Amount)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("log(1 + Amount)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True)
    out2 = figures_dir / "eda_creditcard_amount_distribution.png"
    fig.tight_layout()
    fig.savefig(out2, dpi=150)
    plt.close(fig)
    saved_paths.append(out2)

    # 3. Time Distribution (Hourly)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    hours_normal = df.loc[df["Class"] == 0, "Time"] / 3600.0
    hours_fraud = df.loc[df["Class"] == 1, "Time"] / 3600.0
    ax.hist(hours_normal, bins=48, density=True, alpha=0.55, color=ACCENT_CYAN, label="Normal (Class=0)")
    ax.hist(hours_fraud, bins=48, density=True, alpha=0.65, color=ACCENT_AMBER, label="Fraud (Class=1)")
    ax.set_title("Transaction Timing Over 48-Hour Window", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Elapsed Time (Hours)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True)
    out3 = figures_dir / "eda_creditcard_time_distribution.png"
    fig.tight_layout()
    fig.savefig(out3, dpi=150)
    plt.close(fig)
    saved_paths.append(out3)

    return saved_paths


def generate_paysim_eda_figures(df: pd.DataFrame, figures_dir: Path) -> List[Path]:
    """Generate EDA visualizations for the secondary PaySim dataset."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_financial_dark_style()
    saved_paths: List[Path] = []

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ct = pd.crosstab(df["type"], df["isFraud"])
    x = np.arange(len(ct.index))
    width = 0.38
    ax.bar(x - width / 2, ct.get(0, 0), width, label="Normal (0)", color=ACCENT_BLUE)
    ax.bar(x + width / 2, ct.get(1, 0), width, label="Fraud (1)", color=ACCENT_RED)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(ct.index, rotation=15)
    ax.set_title("PaySim Dataset — Transaction Type vs Fraud (Log Scale)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Count (log scale)")
    ax.legend()
    ax.grid(axis="y")
    out = figures_dir / "eda_paysim_type_distribution.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    saved_paths.append(out)

    return saved_paths


def format_eda_markdown(summaries: List[Dict[str, Any]], figure_paths: List[Path]) -> str:
    """Format multi-dataset EDA findings into a clean Markdown report."""
    lines: List[str] = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        "Generated automatically from raw dataset statistics without model training or label leakage.",
        "",
    ]

    for summary in summaries:
        name = summary["dataset_name"]
        meta = summary["file_metadata"]
        shape = summary["shape"]
        val = summary["validation"]
        cls = summary["class_distribution"]
        lines.extend(
            [
                f"## Dataset: `{name}`",
                f"- **Source Path:** `{meta['path']}`",
                f"- **Format & Size:** `{meta['file_format']}` | Compressed: `{meta['compressed_size_mb']} MB` | Uncompressed: `{meta['uncompressed_size_mb']} MB`",
                f"- **Shape:** `{shape['rows']:,}` rows × `{shape['columns']}` columns",
                f"- **Target Label Column:** `{summary['target_column']}`",
                f"- **Schema Validation:** `{'PASSED' if val['is_valid'] else 'FAILED'}`",
                f"- **Missing Values:** `{val['missing_values_total']}`",
                f"- **Duplicate Rows:** `{val['duplicate_rows']:,}`",
                f"- **Class Balance:** Normal (`0`): `{cls['normal_0']:,}` | Fraud (`1`): `{cls['fraud_1']:,}` (`{cls['fraud_percentage']}%`, ratio `{cls['imbalance_ratio']}:1`)",
            ]
        )
        if summary["duplicate_by_class"]:
            dc = summary["duplicate_by_class"]
            lines.append(
                f"- **Duplicates by Class:** Normal duplicates: `{dc.get('normal_duplicates', 0):,}`, Fraud duplicates: `{dc.get('fraud_duplicates', 0):,}`"
            )
        if summary["amount_stats"]:
            lines.append("- **Transaction Amount Summary:**")
            for k, stats in summary["amount_stats"].items():
                lines.append(
                    f"  - *{k.title()}:* mean=`{stats['mean']}`, median=`{stats['median']}`, p95=`{stats['p95']}`, max=`{stats['max']}`"
                )
        if "transaction_type_breakdown" in summary["extra"]:
            lines.append("- **Transaction Type Breakdown (PaySim):**")
            for tx_type, counts in summary["extra"]["transaction_type_breakdown"].items():
                lines.append(
                    f"  - `{tx_type}`: total=`{counts['total']:,}`, normal=`{counts['normal']:,}`, fraud=`{counts['fraud']:,}`"
                )
        lines.append("")

    lines.extend(
        [
            "## Experimental Design Recommendation for Preprocessing & Modeling",
            "- **Primary Modeling Dataset (`creditcard`):** 30 continuous numerical features (`Time`, `V1`–`V28`, `Amount`), 0 missing values, ideally suited for an MSE Reconstruction Autoencoder + Isolation Forest + One-Class SVM.",
            "- **Secondary Dataset (`paysim`):** 6.36M mobile-money event logs with mixed categorical/identifier columns (`type`, `nameOrig`, `nameDest`) and fraud concentrated strictly in `TRANSFER` and `CASH_OUT` types. Can be preserved as a documented secondary benchmark or separate experiment if desired.",
            "- **Duplicate Handling Note:** `creditcard` contains duplicate rows—we should keep test leakage zero by deduplicating before splitting and explicitly reporting duplicate counts.",
            "",
            "## Generated Figures",
        ]
    )
    for fig in figure_paths:
        lines.append(f"- `{fig.as_posix()}`")
    lines.append("")
    return "\n".join(lines)


def run_eda_stage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the exploratory data analysis pipeline for configured datasets."""
    figures_dir = Path(config["paths"]["reports_figures_dir"])
    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, Any]] = []
    all_figures: List[Path] = []

    # 1. Primary dataset: Credit Card
    primary_cfg = config["datasets"]["primary"]
    cc_meta = inspect_file_metadata(primary_cfg["path"])
    cc_df = load_dataset(primary_cfg["path"])
    cc_val = validate_creditcard_dataframe(
        cc_df,
        require_target=True,
        required_features=CREDITCARD_FEATURE_COLUMNS,
        target_column=primary_cfg["target_column"],
    )
    cc_summary = compute_eda_summary(
        cc_df, primary_cfg["name"], primary_cfg["target_column"], cc_meta, cc_val
    )
    summaries.append(cc_summary)
    all_figures.extend(generate_creditcard_eda_figures(cc_df, figures_dir))
    del cc_df

    # 2. Secondary dataset: PaySim (optional if configured and exists)
    secondary_cfg: Optional[Dict[str, Any]] = config["datasets"].get("secondary")
    if secondary_cfg and Path(secondary_cfg["path"]).exists():
        ps_meta = inspect_file_metadata(secondary_cfg["path"])
        ps_df = load_dataset(secondary_cfg["path"])
        ps_val = validate_generic_dataframe(
            ps_df,
            required_columns=PAYSIM_COLUMNS,
            target_column=secondary_cfg["target_column"],
        )
        ps_summary = compute_eda_summary(
            ps_df, secondary_cfg["name"], secondary_cfg["target_column"], ps_meta, ps_val
        )
        summaries.append(ps_summary)
        all_figures.extend(generate_paysim_eda_figures(ps_df, figures_dir))
        del ps_df

    json_out = metrics_dir / "eda_summary.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    md_out = Path("reports") / "eda_report.md"
    md_out.write_text(format_eda_markdown(summaries, all_figures), encoding="utf-8")

    return {
        "summaries": summaries,
        "json_report": str(json_out),
        "markdown_report": str(md_out),
        "figures": [str(p) for p in all_figures],
    }
