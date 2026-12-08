"""Financial Anomaly Detection Console — Single-Shell Streamlit Entrypoint."""

from pathlib import Path
import sys

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.data_service import load_dashboard_bundle
from dashboard.components.styles import SVG_SHIELD, inject_dashboard_css
from dashboard.views.anomaly_explorer import render_anomaly_explorer_view
from dashboard.views.benchmarks import render_benchmarks_view
from dashboard.views.csv_scoring import render_csv_scoring_view
from dashboard.views.transactions import render_transactions_view


st.set_page_config(
    page_title="Transaction Anomaly Console",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading transaction console...")
def get_cached_bundle():
    return load_dashboard_bundle(PROJECT_ROOT / "config.yaml")


def main() -> None:
    inject_dashboard_css()

    st.markdown(
        f"""
        <div class="console-header">
            {SVG_SHIELD}
            <div>
                <div class="console-title">Transaction Anomaly Console</div>
                <div class="console-subtitle">Reconstruction-error monitoring, feature explainability &amp; batch scoring</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        bundle = get_cached_bundle()
    except FileNotFoundError as exc:
        st.error(
            f"Required artifact missing: {exc}. Run the pipeline stages (`preprocess`, `train`, `calibrate`, `baselines`, `evaluate`) first."
        )
        return

    with st.sidebar:
        st.markdown("### Workspace")
        section = st.radio(
            "Workspace",
            options=[
                "Transactions",
                "Anomaly Explorer",
                "Model Benchmarks",
                "Score CSV",
            ],
            label_visibility="collapsed",
        )

    if section == "Transactions":
        render_transactions_view(bundle)
    elif section == "Anomaly Explorer":
        render_anomaly_explorer_view(bundle)
    elif section == "Model Benchmarks":
        render_benchmarks_view(bundle)
    else:
        render_csv_scoring_view(bundle)


if __name__ == "__main__":
    main()
