"""Anomaly Explorer workspace: error distributions and per-transaction feature explainability."""

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.styles import (
    PALETTE,
    render_kpi_card,
    render_status_badge,
    style_plotly_figure,
)
from src.explainability.explainer import TransactionExplainer


def render_anomaly_explorer_view(bundle: Dict[str, Any]) -> None:
    scored_df: pd.DataFrame = bundle["scored_df"]
    raw_test_df: pd.DataFrame = bundle["raw_test_df"]
    threshold_cfg: Dict[str, Any] = bundle["threshold_cfg"]
    explainer: TransactionExplainer = bundle["explainer"]

    threshold = float(threshold_cfg["selected_threshold"])
    inv_threshold = float(threshold_cfg["investigation_threshold"])

    st.subheader("Anomaly Distribution & Top Alerts")
    col_left, col_right = st.columns(2)

    with col_left:
        normal_vals = np.log10(
            np.clip(scored_df.loc[scored_df["status"] == "Normal", "reconstruction_error"], 1e-6, None)
        )
        flagged_vals = np.log10(
            np.clip(scored_df.loc[scored_df["status"] != "Normal", "reconstruction_error"], 1e-6, None)
        )

        hist_fig = go.Figure()
        hist_fig.add_trace(
            go.Histogram(
                x=normal_vals,
                nbinsx=60,
                name="Normal",
                marker_color=PALETTE["blue"],
                opacity=0.65,
            )
        )
        hist_fig.add_trace(
            go.Histogram(
                x=flagged_vals,
                nbinsx=45,
                name="Flagged",
                marker_color=PALETTE["investigation"],
                opacity=0.80,
            )
        )
        hist_fig.add_vline(
            x=float(np.log10(threshold)),
            line_dash="dash",
            line_color=PALETTE["suspicious"],
            annotation_text=f"Threshold ({threshold:.2f})",
        )
        hist_fig.add_vline(
            x=float(np.log10(inv_threshold)),
            line_dash="dot",
            line_color=PALETTE["investigation"],
            annotation_text=f"Investigation ({inv_threshold:.2f})",
        )
        hist_fig.update_layout(barmode="overlay")
        hist_fig.update_xaxes(title="log10(Reconstruction Error)")
        hist_fig.update_yaxes(title="Count")
        style_plotly_figure(hist_fig, "Reconstruction Error Distribution", height=360)
        st.plotly_chart(hist_fig, width="stretch")

    with col_right:
        norm_sample = scored_df[scored_df["status"] == "Normal"].sample(
            n=min(2500, int((scored_df["status"] == "Normal").sum())), random_state=42
        )
        susp_pts = scored_df[scored_df["status"] == "Suspicious"]
        inv_pts = scored_df[scored_df["status"] == "Requires Investigation"]

        scat_fig = go.Figure()
        scat_fig.add_trace(
            go.Scattergl(
                x=norm_sample["Amount"],
                y=norm_sample["reconstruction_error"],
                mode="markers",
                name="Normal (sample)",
                marker=dict(color=PALETTE["blue"], size=4, opacity=0.45),
                text=norm_sample["TransactionID"],
            )
        )
        scat_fig.add_trace(
            go.Scattergl(
                x=susp_pts["Amount"],
                y=susp_pts["reconstruction_error"],
                mode="markers",
                name="Suspicious",
                marker=dict(color=PALETTE["suspicious"], size=6, symbol="diamond"),
                text=susp_pts["TransactionID"],
            )
        )
        scat_fig.add_trace(
            go.Scattergl(
                x=inv_pts["Amount"],
                y=inv_pts["reconstruction_error"],
                mode="markers",
                name="Requires Investigation",
                marker=dict(color=PALETTE["investigation"], size=7, symbol="x"),
                text=inv_pts["TransactionID"],
            )
        )
        scat_fig.add_hline(y=threshold, line_dash="dash", line_color=PALETTE["suspicious"])
        scat_fig.update_yaxes(type="log", title="Reconstruction Error (log scale)")
        scat_fig.update_xaxes(title="Transaction Amount")
        style_plotly_figure(scat_fig, "Amount vs. Reconstruction Error", height=360)
        st.plotly_chart(scat_fig, width="stretch")

    top_anomalies = scored_df.sort_values("reconstruction_error", ascending=False).head(15)
    st.dataframe(
        top_anomalies[
            [
                "TransactionID",
                "Amount",
                "Time",
                "reconstruction_error",
                "anomaly_score",
                "status",
                "top_contributing_features",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "TransactionID": st.column_config.TextColumn("Transaction ID"),
            "Amount": st.column_config.NumberColumn("Amount", format="%.2f"),
            "Time": st.column_config.NumberColumn("Time (s)", format="%.0f"),
            "reconstruction_error": st.column_config.NumberColumn("Recon Error", format="%.4f"),
            "anomaly_score": st.column_config.NumberColumn("Anomaly Score (x)", format="%.2f"),
            "status": st.column_config.TextColumn("Status"),
            "top_contributing_features": st.column_config.TextColumn("Top Contributing Features"),
        },
    )

    st.subheader("Transaction Feature Inspector")
    candidate_ids = top_anomalies["TransactionID"].tolist()
    default_tx = st.session_state.get("inspect_tx_id", candidate_ids[0])
    if default_tx not in scored_df["TransactionID"].values:
        default_tx = candidate_ids[0]

    chosen_mode = st.radio(
        "Select source",
        ["Top Flagged Anomalies", "Lookup Any Transaction ID"],
        horizontal=True,
    )
    if chosen_mode == "Top Flagged Anomalies":
        default_idx = candidate_ids.index(default_tx) if default_tx in candidate_ids else 0
        tx_id = st.selectbox("Transaction ID", options=candidate_ids, index=default_idx)
    else:
        tx_id = st.text_input("Transaction ID", value=default_tx).strip()

    match_rows = raw_test_df[raw_test_df["TransactionID"] == tx_id]
    if match_rows.empty:
        st.warning(f"Transaction ID '{tx_id}' not found in held-out stream.")
        return

    exp = explainer.explain_transaction(match_rows.iloc[[0]], transaction_id=tx_id, top_k=10)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Transaction", exp.transaction_id, "Inspected record", PALETTE["blue"])
    with k2:
        render_kpi_card("Reconstruction Error", f"{exp.reconstruction_error:.4f}", f"Threshold: {exp.threshold:.4f}", PALETTE["cyan"])
    with k3:
        render_kpi_card("Anomaly Score", f"{exp.anomaly_score:.2f}x", "Relative to threshold", PALETTE["suspicious"])
    with k4:
        st.markdown(
            f"""<div class="metric-strip-item" style="border-left-color: {PALETTE['investigation']};">
            <div class="metric-label">Status</div>
            <div style="margin: 4px 0;">{render_status_badge(exp.status)}</div>
            <div class="metric-sub">Statistical deviation signal</div></div>""",
            unsafe_allow_html=True,
        )

    st.info(exp.narrative)

    top_df = exp.feature_breakdown.head(12).iloc[::-1]
    bar_fig = go.Figure(
        go.Bar(
            x=top_df["Contribution (%)"],
            y=top_df["Feature"],
            orientation="h",
            marker_color=PALETTE["cyan"],
            text=[f"{v:.1f}%" for v in top_df["Contribution (%)"]],
            textposition="outside",
        )
    )
    bar_fig.update_xaxes(title="Share of Total Reconstruction Error (%)")
    style_plotly_figure(bar_fig, f"Top Feature Deviations — {exp.transaction_id}", height=350)
    st.plotly_chart(bar_fig, width="stretch")

    with st.expander("View all 30 feature reconstruction values"):
        st.dataframe(exp.feature_breakdown, width="stretch", hide_index=True)
