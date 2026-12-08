"""Design tokens, CSS theme, SVG icons, and Plotly layout helpers for the Streamlit console."""

import plotly.graph_objects as go
import streamlit as st


PALETTE = {
    "bg": "#0B1220",
    "surface": "#111A2E",
    "surface_alt": "#162036",
    "border": "#1E293B",
    "text": "#F8FAFC",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
    "blue": "#38BDF8",
    "cyan": "#22D3EE",
    "normal": "#10B981",
    "suspicious": "#F59E0B",
    "investigation": "#F43F5E",
}

SVG_SHIELD = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
    'stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
    '<path d="m9 12 2 2 4-4"/></svg>'
)


def inject_dashboard_css() -> None:
    """Apply dark-navy financial terminal styling with proper header clearance and crisp sidebar nav."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {PALETTE["text"]};
        }}
        code, pre, .mono-val {{
            font-family: 'Fira Code', monospace !important;
            font-variant-numeric: tabular-nums;
        }}
        .stApp {{
            background-color: {PALETTE["bg"]};
        }}
        /* Keep Streamlit top toolbar unobtrusive and clear of main content */
        header[data-testid="stHeader"] {{
            background-color: rgba(11, 18, 32, 0.85);
            backdrop-filter: blur(6px);
            border-bottom: 1px solid {PALETTE["border"]};
            height: 3rem;
        }}
        .block-container {{
            padding-top: 4.25rem !important;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #080E1A;
            border-right: 1px solid {PALETTE["border"]};
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 3.5rem !important;
        }}
        /* Style sidebar radio options as clean console navigation items */
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 6px;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 8px 12px;
            margin: 0;
            cursor: pointer;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {PALETTE["surface"]};
            border-color: {PALETTE["border"]};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {PALETTE["surface_alt"]};
            border-color: rgba(56, 189, 248, 0.45);
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label p {{
            font-size: 0.92rem;
            font-weight: 500;
            color: {PALETTE["text"]};
        }}
        /* Quiet left-accented KPI strip */
        .metric-strip-item {{
            border-left: 3px solid {PALETTE["border"]};
            padding: 4px 0 4px 12px;
            margin-bottom: 10px;
        }}
        .metric-label {{
            font-size: 0.78rem;
            color: {PALETTE["text_muted"]};
            font-weight: 500;
            margin-bottom: 2px;
        }}
        .metric-value {{
            font-family: 'Fira Code', monospace;
            font-size: 1.5rem;
            font-weight: 600;
            color: {PALETTE["text"]};
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .metric-sub {{
            font-size: 0.76rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 2px;
        }}
        .status-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 4px;
            font-size: 0.8rem;
            font-weight: 600;
            border: 1px solid transparent;
        }}
        .badge-normal {{
            background-color: rgba(16, 185, 129, 0.14);
            color: #34D399;
            border-color: rgba(16, 185, 129, 0.35);
        }}
        .badge-suspicious {{
            background-color: rgba(245, 158, 11, 0.14);
            color: #FBBF24;
            border-color: rgba(245, 158, 11, 0.35);
        }}
        .badge-investigation {{
            background-color: rgba(244, 63, 94, 0.16);
            color: #FB7185;
            border-color: rgba(244, 63, 94, 0.40);
        }}
        .console-header {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 6px 0 14px 0;
            border-bottom: 1px solid {PALETTE["border"]};
            margin-bottom: 20px;
        }}
        .console-title {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {PALETTE["text"]};
            line-height: 1.25;
            margin: 0;
        }}
        .console-subtitle {{
            font-size: 0.86rem;
            color: {PALETTE["text_secondary"]};
            line-height: 1.35;
            margin: 3px 0 0 0;
        }}
        button:focus-visible, input:focus-visible, select:focus-visible {{
            outline: 2px solid {PALETTE["cyan"]} !important;
            outline-offset: 2px !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            *, *::before, *::after {{
                transition: none !important;
                animation: none !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str, value: str, subtext: str = "", accent: str = PALETTE["blue"]
) -> None:
    """Render an uncluttered, left-accented metric item with tabular figures."""
    st.markdown(
        f"""
        <div class="metric-strip-item" style="border-left-color: {accent};">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(status: str) -> str:
    """Return HTML status pill with accessible text label."""
    if status == "Normal":
        cls = "badge-normal"
    elif status == "Suspicious":
        cls = "badge-suspicious"
    else:
        cls = "badge-investigation"
    return f'<span class="status-badge {cls}">{status}</span>'


def style_plotly_figure(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply unified dark-navy styling to Plotly visualizations."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=PALETTE["text"], family="Fira Sans"), x=0.02, y=0.95),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text_secondary"], family="Fira Sans", size=12),
        height=height,
        margin=dict(l=52, r=24, t=54, b=42),
        legend=dict(
            bgcolor="rgba(11, 18, 32, 0.85)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(color=PALETTE["text_secondary"]),
        ),
        xaxis=dict(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
        yaxis=dict(gridcolor=PALETTE["border"], zerolinecolor=PALETTE["border"]),
    )
    return fig
