"""Model Benchmarks workspace: clean evaluation metrics, confusion matrix, and threshold trade-offs."""

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.styles import PALETTE, render_kpi_card, style_plotly_figure


def render_benchmarks_view(bundle: Dict[str, Any]) -> None:
    eval_summary: Dict[str, Any] = bundle["eval_summary"]

    comp_df = pd.DataFrame(eval_summary["model_comparison"])
    ae_row = comp_df[comp_df["model_name"] == "Autoencoder"].iloc[0]

    st.subheader("Held-Out Evaluation Summary")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Precision", f"{ae_row['precision']:.4f}", f"{int(ae_row['false_positives']):,} false positives", PALETTE["blue"])
    with k2:
        render_kpi_card("Recall", f"{ae_row['recall_detection_rate']:.4f}", f"{int(ae_row['true_positives'])} / {int(ae_row['total_known_frauds'])} caught", PALETTE["cyan"])
    with k3:
        render_kpi_card("F1-Score", f"{ae_row['f1_score']:.4f}", f"FPR: {ae_row['false_positive_rate']:.4f}", PALETTE["normal"])
    with k4:
        render_kpi_card("ROC-AUC", f"{ae_row['roc_auc']:.4f}", "Overall ranking", PALETTE["text"])
    with k5:
        render_kpi_card("PR-AUC", f"{ae_row['pr_auc']:.4f}", "Imbalanced precision-recall", PALETTE["suspicious"])

    st.subheader("Unsupervised Model Comparison")
    display_comp = comp_df[
        [
            "model_name",
            "true_positives",
            "total_known_frauds",
            "false_positives",
            "false_negatives",
            "precision",
            "recall_detection_rate",
            "f1_score",
            "false_positive_rate",
            "roc_auc",
            "pr_auc",
            "inference_time_seconds",
        ]
    ].rename(
        columns={
            "model_name": "Model",
            "true_positives": "TP",
            "total_known_frauds": "Total Frauds",
            "false_positives": "FP",
            "false_negatives": "FN",
            "precision": "Precision",
            "recall_detection_rate": "Recall",
            "f1_score": "F1-Score",
            "false_positive_rate": "FPR",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "inference_time_seconds": "Infer Time (s)",
        }
    )
    st.dataframe(display_comp, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_comp = go.Figure()
        for col_name, label, color in [
            ("precision", "Precision", PALETTE["blue"]),
            ("recall_detection_rate", "Recall", PALETTE["cyan"]),
            ("f1_score", "F1-Score", PALETTE["normal"]),
            ("pr_auc", "PR-AUC", PALETTE["suspicious"]),
        ]:
            fig_comp.add_trace(
                go.Bar(
                    name=label,
                    x=comp_df["model_name"].tolist(),
                    y=comp_df[col_name].tolist(),
                    marker_color=color,
                )
            )
        fig_comp.update_layout(barmode="group")
        fig_comp.update_yaxes(title="Score", range=[0, 1.0])
        style_plotly_figure(fig_comp, "Precision, Recall, F1 & PR-AUC Comparison", height=360)
        st.plotly_chart(fig_comp, width="stretch")

    with c2:
        cm = [
            [int(ae_row["true_negatives"]), int(ae_row["false_positives"])],
            [int(ae_row["false_negatives"]), int(ae_row["true_positives"])],
        ]
        cm_fig = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Predicted Normal", "Predicted Anomaly"],
                y=["Actual Normal", "Actual Fraud"],
                text=[[f"{cm[0][0]:,}", f"{cm[0][1]:,}"], [f"{cm[1][0]:,}", f"{cm[1][1]:,}"]],
                texttemplate="%{text}",
                textfont=dict(size=15, color="#FFFFFF"),
                colorscale=[[0, "#111A2E"], [1, "#0284C7"]],
                showscale=False,
            )
        )
        style_plotly_figure(cm_fig, "Autoencoder Confusion Matrix", height=360)
        st.plotly_chart(cm_fig, width="stretch")

    st.subheader("Threshold Trade-Off Analysis")
    thresh_df = pd.DataFrame(eval_summary["threshold_analysis"])
    t_fig = go.Figure()
    t_fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold_name"],
            y=thresh_df["recall_detection_rate"],
            mode="lines+markers",
            name="Recall",
            line=dict(color=PALETTE["cyan"], width=2),
        )
    )
    t_fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold_name"],
            y=thresh_df["precision"],
            mode="lines+markers",
            name="Precision",
            line=dict(color=PALETTE["blue"], width=2),
        )
    )
    t_fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold_name"],
            y=thresh_df["f1_score"],
            mode="lines+markers",
            name="F1-Score",
            line=dict(color=PALETTE["normal"], width=2),
        )
    )
    t_fig.update_yaxes(title="Score", range=[0, 1.0])
    style_plotly_figure(t_fig, "Precision / Recall / F1 Across Validation Thresholds", height=340)
    st.plotly_chart(t_fig, width="stretch")
