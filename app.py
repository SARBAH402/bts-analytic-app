import streamlit as st

from src.data_loader import get_bi_parquet_path
from src.tab_audit import render_audit
from src.tab_decisions import render_decisions
from src.tab_overview import render_overview
from src.tab_predictor import render_predictor

st.set_page_config(
    page_title="BTS Flight Operations & Reliability Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3.6rem;
            padding-bottom: 2rem;
            max-width: 1400px;
        }
        .app-header {
            margin-bottom: 0.75rem;
        }
        .app-title {
            font-size: 1.9rem;
            font-weight: 700;
            color: #1E293B;
            line-height: 1.25;
            margin-bottom: 0.2rem;
            letter-spacing: -0.02em;
        }
        .app-subtitle {
            font-size: 0.92rem;
            color: #64748B;
            margin-bottom: 0.5rem;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            text-align: center;
        }
        .kpi-title {
            font-size: 0.85rem;
            font-weight: 600;
            color: #475569;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 2.05rem;
            font-weight: 700;
            color: #1E293B;
            line-height: 1.15;
            margin-bottom: 0.75rem;
        }
        .kpi-deltas {
            display: flex;
            justify-content: space-between;
            border-top: 1px solid #F1F5F9;
            padding-top: 0.55rem;
        }
        .kpi-delta-col {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            gap: 2px;
        }
        .kpi-delta-right {
            align-items: flex-end;
        }
        .kpi-delta-val {
            font-size: 0.82rem;
            font-weight: 700;
        }
        .kpi-delta-lbl {
            font-size: 0.72rem;
            color: #64748B;
        }
        .pred-kpi-wrap {
            padding-bottom: 32px;
            box-sizing: border-box;
            width: 100%;
        }
        .pred-kpi-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            height: 112px;
            width: 100%;
        }
        .pred-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            padding: 0.65rem 0.85rem;
            height: 112px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            text-align: center;
            gap: 3px;
            overflow: hidden;
        }
        .pred-kpi-title {
            font-size: 0.8rem;
            font-weight: 600;
            color: #475569;
        }
        .pred-kpi-value {
            font-size: 1.48rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 2px 0;
        }
        .pred-kpi-sub {
            font-size: 0.74rem;
            color: #64748B;
            line-height: 1.25;
        }
        .playbook-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    min-height: 260px;
    height: 100%;
    display: flex;
    flex-direction: column;
}

div[data-testid="stHorizontalBlock"]:has(.playbook-card) {
    align-items: stretch;
}

div[data-testid="stColumn"]:has(.playbook-card) > div,
div[data-testid="stColumn"]:has(.playbook-card) [data-testid="stVerticalBlock"],
div[data-testid="stColumn"]:has(.playbook-card) [data-testid="stElementContainer"],
div[data-testid="stColumn"]:has(.playbook-card) [data-testid="stMarkdown"],
div[data-testid="stColumn"]:has(.playbook-card) [data-testid="stMarkdownContainer"] {
    height: 100%;
}
        .playbook-tag {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.2rem;
        }
        .playbook-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.35rem;
        }
        .playbook-stats {
            font-size: 0.84rem;
            font-weight: 600;
            color: #334155;
        }
        .playbook-kpis {
            font-size: 0.76rem;
            color: #64748B;
            padding-bottom: 0.55rem;
            margin-bottom: 0.55rem;
            border-bottom: 1px solid #F1F5F9;
        }
        .playbook-action {
            font-size: 0.81rem;
            color: #334155;
            line-height: 1.42;
        }
        .chart-title {
            text-align: center;
            font-size: 1.08rem;
            font-weight: 700;
            color: #1E293B;
            margin-top: 0.1rem;
            margin-bottom: 0.2rem;
        }
        .chart-subtitle {
            text-align: center;
            font-size: 0.8rem;
            color: #64748B;
            margin-bottom: 0.55rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
        <div class="app-title">Flight Operations &amp; Reliability Analytics</div>
        <div class="app-subtitle">U.S. Bureau of Transportation Statistics (2018–2023) · 38.3M Domestic Flights</div>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    bi_parquet_path = get_bi_parquet_path()
except Exception as exc:
    st.error(f"Failed to load BTS dashboard data from Hugging Face: {exc}")
    st.stop()

tab_overview, tab_predictor, tab_decisions, tab_audit = st.tabs(
    ["Overview", "Predictor", "Decisions", "Audit"]
)

with tab_overview:
    render_overview(bi_parquet_path)

with tab_predictor:
    render_predictor()

with tab_decisions:
    render_decisions()

with tab_audit:
    render_audit()