"""Transactions workspace: overview metrics and searchable/filterable transaction log."""

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.styles import (
    PALETTE,
    render_kpi_card,
    render_status_badge,
    style_plotly_figure,
)


def render_transactions_view(bundle: Dict[str, Any]) -> None:
    scored_df: pd.DataFrame = bundle["scored_df"]
    threshold_cfg: Dict[str, Any] = bundle["threshold_cfg"]

    total_tx = len(scored_df)
    normal_cnt = int((scored_df["status"] == "Normal").sum())
    suspicious_cnt = int((scored_df["status"] == "Suspicious").sum())
    investigate_cnt = int((scored_df["status"] == "Requires Investigation").sum())
    flagged_cnt = suspicious_cnt + investigate_cnt
    anomaly_rate = (flagged_cnt / max(total_tx, 1)) * 100.0

    st.subheader("Transaction Overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Analysed", f"{total_tx:,}", "Held-out stream", PALETTE["blue"])
    with c2:
        render_kpi_card(
            "Normal",
            f"{normal_cnt:,}",
            f"{(normal_cnt / max(total_tx, 1)) * 100:.2f}% within baseline",
            PALETTE["normal"],
        )
    with c3:
        render_kpi_card("Suspicious", f"{suspicious_cnt:,}", "1.0x–1.5x threshold", PALETTE["suspicious"])
    with c4:
        render_kpi_card("Requires Investigation", f"{investigate_cnt:,}", ">= 1.5x threshold", PALETTE["investigation"])
    with c5:
        render_kpi_card("Flagged Rate", f"{anomaly_rate:.2f}%", f"{flagged_cnt:,} total flagged", PALETTE["cyan"])

    # Compact horizontal bar chart with clean log ticks and headroom for labels
    labels = ["Requires Investigation", "Suspicious", "Normal"]
    counts = [investigate_cnt, suspicious_cnt, normal_cnt]
    colors = [PALETTE["investigation"], PALETTE["suspicious"], PALETTE["normal"]]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=counts,
            orientation="h",
            marker_color=colors,
            text=[f"  {c:,}" for c in counts],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(
        type="log",
        title="Transaction Count (log scale)",
        tickvals=[10, 100, 1000, 10000, 100000],
        ticktext=["10", "100", "1,000", "10,000", "100,000"],
        range=[1, 5.4],
    )
    style_plotly_figure(
        fig,
        f"Classification Breakdown (Threshold: {threshold_cfg['selected_threshold']:.2f})",
        height=230,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Transaction Monitoring")
    f1, f2, f3, f4, f5 = st.columns([1.8, 2.2, 1.1, 0.9, 1.1])
    with f1:
        search_id = st.text_input("Search ID", placeholder="e.g. TXN-040433")
    with f2:
        status_filter = st.multiselect(
            "Status",
            options=["Normal", "Suspicious", "Requires Investigation"],
            default=["Suspicious", "Requires Investigation"],
        )
    with f3:
        min_amount = st.number_input("Min Amount", min_value=0.0, value=0.0, step=10.0)
    with f4:
        max_rows = st.selectbox("Rows", options=[50, 100, 250, 500], index=1)
    with f5:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        sort_desc = st.checkbox("Highest Score", value=True)

    filtered = scored_df.copy()
    if search_id.strip():
        filtered = filtered[
            filtered["TransactionID"].str.contains(search_id.strip(), case=False, na=False)
        ]
    if status_filter:
        filtered = filtered[filtered["status"].isin(status_filter)]
    if min_amount > 0:
        filtered = filtered[filtered["Amount"] >= min_amount]

    filtered = filtered.sort_values("anomaly_score", ascending=not sort_desc)

    display_cols = [
        "TransactionID",
        "Amount",
        "Time",
        "reconstruction_error",
        "anomaly_score",
        "status",
        "top_contributing_features",
    ]
    st.caption(f"Showing {min(len(filtered), max_rows):,} of {len(filtered):,} matching transactions")
    st.dataframe(
        filtered[display_cols].head(max_rows),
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

    if not filtered.empty:
        selected_tx = st.selectbox(
            "Pin a transaction to inspect in Anomaly Explorer",
            options=filtered["TransactionID"].head(50).tolist(),
        )
        if selected_tx:
            row = filtered[filtered["TransactionID"] == selected_tx].iloc[0]
            st.markdown(
                f"**{selected_tx}** &nbsp; {render_status_badge(row['status'])} &nbsp; "
                f"`Amount: {row['Amount']:.2f}` &nbsp; `Error: {row['reconstruction_error']:.4f}` &nbsp; "
                f"`Score: {row['anomaly_score']:.2f}x`",
                unsafe_allow_html=True,
            )
            st.session_state["inspect_tx_id"] = selected_tx
