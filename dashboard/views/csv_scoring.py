"""Score CSV workspace: supports both pre-trained Credit Card scoring and universal any-schema datasets."""

import hashlib
import io
from typing import Any, Dict

import pandas as pd
import streamlit as st

from dashboard.components.data_service import validate_and_score_uploaded_csv
from dashboard.components.styles import PALETTE, render_kpi_card
from src.data.loader import CREDITCARD_FEATURE_COLUMNS
from src.detection.engine import AnomalyDetectionEngine
from src.evaluation.evaluator import compute_classification_metrics
from src.explainability.explainer import TransactionExplainer
from src.preprocessing.universal import (
    load_uploaded_csv_or_zip,
    run_universal_unsupervised_pipeline,
)


def _score_uploaded_bytes(
    file_bytes: bytes,
    filename: str,
    engine: AnomalyDetectionEngine,
    explainer: TransactionExplainer,
) -> Dict[str, Any]:
    """Score uploaded CSV/ZIP bytes once and return all results for session caching."""
    uploaded_df = load_uploaded_csv_or_zip(io.BytesIO(file_bytes), filename)
    is_creditcard_schema = all(col in uploaded_df.columns for col in CREDITCARD_FEATURE_COLUMNS)

    if is_creditcard_schema:
        scored_df, meta = validate_and_score_uploaded_csv(uploaded_df, engine)
        eval_metrics = None
        label_col = "Class" if "Class" in uploaded_df.columns else None
        if label_col is not None and set(uploaded_df[label_col].dropna().unique()).issubset({0, 1}):
            if len(uploaded_df[label_col].unique()) > 1:
                eval_metrics = compute_classification_metrics(
                    y_true=uploaded_df[label_col].astype(int).to_numpy(),
                    y_pred=scored_df["is_anomaly"].to_numpy(),
                    scores=scored_df["reconstruction_error"].to_numpy(),
                    inference_seconds=0.0,
                    model_name="Pre-trained Autoencoder",
                )
        return {
            "mode": "pretrained_creditcard",
            "scored_df": scored_df,
            "meta": meta,
            "explain_source_df": uploaded_df,
            "explainer": explainer,
            "eval_metrics": eval_metrics,
            "label_col": label_col,
            "feature_columns": list(CREDITCARD_FEATURE_COLUMNS),
        }

    uni_res = run_universal_unsupervised_pipeline(uploaded_df)
    return {
        "mode": "universal_adaptive",
        "scored_df": uni_res["scored_df"],
        "meta": uni_res["meta"],
        "explain_source_df": uni_res["feat_df"],
        "explainer": uni_res["explainer"],
        "eval_metrics": uni_res["eval_metrics"],
        "label_col": uni_res["label_column_detected"],
        "feature_columns": uni_res["feature_columns"],
    }


def render_csv_scoring_view(bundle: Dict[str, Any]) -> None:
    engine: AnomalyDetectionEngine = bundle["engine"]
    explainer: TransactionExplainer = bundle["explainer"]
    raw_test_df: pd.DataFrame = bundle["raw_test_df"]

    st.subheader("Batch CSV / ZIP Scoring")
    st.write(
        "Upload any transaction `.csv` or `.csv.zip` to detect anomalous transactions without using fraud labels during inference."
    )

    sample_csv = (
        raw_test_df[["TransactionID"] + CREDITCARD_FEATURE_COLUMNS]
        .head(50)
        .to_csv(index=False)
        .encode("utf-8")
    )
    st.download_button(
        label="Download 50-Row Sample Credit Card CSV",
        data=sample_csv,
        file_name="sample_unlabeled_transactions.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Select Transaction CSV or ZIP", type=["csv", "zip"])
    if uploaded_file is None:
        return

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
    cache_key = f"{uploaded_file.name}:{file_hash}"

    if st.session_state.get("csv_cache_key") != cache_key:
        with st.spinner("Scoring transactions..."):
            try:
                result = _score_uploaded_bytes(file_bytes, uploaded_file.name, engine, explainer)
            except Exception as exc:
                st.error(f"Could not score uploaded file: {exc}")
                return
        st.session_state["csv_cache_key"] = cache_key
        st.session_state["csv_cache_result"] = result
    else:
        result = st.session_state["csv_cache_result"]

    scored_df: pd.DataFrame = result["scored_df"]
    meta: Dict[str, Any] = result["meta"]
    explain_source_df: pd.DataFrame = result["explain_source_df"]
    active_explainer: TransactionExplainer = result["explainer"]
    eval_metrics = result["eval_metrics"]
    label_col = result["label_col"]

    st.success(f"Scored {meta['rows_scored']:,} transactions across {len(result['feature_columns'])} features.")
    if meta.get("missing_cells_imputed", 0) > 0:
        st.warning(f"Imputed {meta['missing_cells_imputed']} missing numeric cell(s) using baseline medians.")
    with st.expander("Features Analysed"):
        st.write(", ".join(f"`{c}`" for c in result["feature_columns"]))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Rows Scored", f"{meta['rows_scored']:,}", "Unsupervised inference", PALETTE["blue"])
    with c2:
        render_kpi_card("Normal", f"{meta['normal_count']:,}", "Within baseline", PALETTE["normal"])
    with c3:
        render_kpi_card("Suspicious", f"{meta['suspicious_count']:,}", "1.0x–1.5x threshold", PALETTE["suspicious"])
    with c4:
        render_kpi_card("Requires Investigation", f"{meta['investigation_count']:,}", ">= 1.5x threshold", PALETTE["investigation"])

    if eval_metrics is not None:
        st.subheader(f"Post-Scoring Test Evaluation (Using Held-Out `{label_col}`)")
        e1, e2, e3, e4, e5 = st.columns(5)
        with e1:
            render_kpi_card(
                "Frauds Caught",
                f"{eval_metrics['true_positives']} / {eval_metrics['total_known_frauds']}",
                f"FP: {eval_metrics['false_positives']:,}",
                PALETTE["cyan"],
            )
        with e2:
            render_kpi_card("Precision", f"{eval_metrics['precision']:.4f}", "Flagged accuracy", PALETTE["blue"])
        with e3:
            render_kpi_card("Recall", f"{eval_metrics['recall_detection_rate']:.4f}", "Detection rate", PALETTE["normal"])
        with e4:
            render_kpi_card("F1-Score", f"{eval_metrics['f1_score']:.4f}", f"ROC-AUC: {eval_metrics['roc_auc']:.4f}", PALETTE["suspicious"])
        with e5:
            render_kpi_card("PR-AUC", f"{eval_metrics['pr_auc']:.4f}", f"FPR: {eval_metrics['false_positive_rate']:.4f}", PALETTE["text"])

    status_filter = st.multiselect(
        "Filter Scored Results by Status",
        options=["Normal", "Suspicious", "Requires Investigation"],
        default=["Suspicious", "Requires Investigation"]
        if (meta["suspicious_count"] + meta["investigation_count"]) > 0
        else ["Normal"],
    )
    filtered_df = scored_df[scored_df["status"].isin(status_filter)] if status_filter else scored_df
    max_preview = min(len(filtered_df), 1000)
    st.caption(
        f"Showing top {max_preview:,} of {len(filtered_df):,} matching rows sorted by anomaly score "
        f"(download CSV for all {len(scored_df):,} scored rows)"
    )
    preview_df = filtered_df.sort_values("anomaly_score", ascending=False).head(max_preview)
    st.dataframe(
        preview_df,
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

    csv_out = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Full Scored CSV",
        data=csv_out,
        file_name="anomaly_detection_results.csv",
        mime="text/csv",
    )

    if not scored_df.empty:
        top_uploaded = scored_df.sort_values("reconstruction_error", ascending=False).head(30)
        chosen_id = st.selectbox(
            "Explain Uploaded Transaction",
            options=top_uploaded["TransactionID"].tolist(),
        )
        if chosen_id:
            row_idx = int(scored_df.index[scored_df["TransactionID"] == chosen_id][0])
            raw_row = explain_source_df.iloc[[row_idx]].copy()
            exp = active_explainer.explain_transaction(raw_row, transaction_id=chosen_id, top_k=8)
            st.info(exp.narrative)
            st.dataframe(exp.feature_breakdown.head(10), width="stretch", hide_index=True)
