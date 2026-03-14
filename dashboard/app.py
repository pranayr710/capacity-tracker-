"""
==========================================================================
STREAMLIT DASHBOARD - System Capacity & Care Load Analytics
==========================================================================
Interactive multi-page dashboard for the UAC Program analytics system.
Run: streamlit run dashboard/app.py
==========================================================================
"""
import sys
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data.data_loader import load_and_process
from analysis.metrics import (
    compute_all_metrics, compute_monthly_aggregates,
    compute_weekly_aggregates, get_kpi_summary
)
from analysis.pressure import compute_all_pressure_metrics
from analysis.eda import (
    plotly_system_load_overview, plotly_cbp_vs_hhs,
    plotly_capacity_stress, plotly_monthly_heatmap
)
from models.forecasting import run_all_forecasts, plot_forecast
from analysis.forecasting import run_system_forecasts

# ---- Page Configuration ----
st.set_page_config(
    page_title="UAC System Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# PREMIUM CSS - Complete UI Overhaul
# ============================================================
st.markdown("""
<style>
    /* ===== HIDE STREAMLIT DEFAULT CHROME ===== */
    #MainMenu {visibility: hidden !important;}
    header {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    .stDeployButton {display: none !important;}
    div[data-testid="stToolbar"] {display: none !important;}
    div[data-testid="stDecoration"] {display: none !important;}
    div[data-testid="stStatusWidget"] {display: none !important;}

    /* ===== FONT ===== */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    html, body, .stMarkdown, .stText, p, li {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* ===== PAGE BACKGROUND ===== */
    .stApp {
        background: linear-gradient(160deg, #0d1117 0%, #111827 40%, #151d2e 100%);
        color: #e2e8f0;
    }
    .main > div { padding-top: 1rem; }
    p, li, .stMarkdown {
        color: #e2e8f0;
    }

    /* ===== SIDEBAR ===== */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1424 0%, #0c1222 100%) !important;
        border-right: 1px solid rgba(78,205,196,0.1);
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li,
    section[data-testid="stSidebar"] label {
        color: #cbd5e1 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
    }

    /* Sidebar nav-item styling */
    div[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(15, 23, 42, 0.5);
        border: 1px solid rgba(255,255,255,0.04);
        border-radius: 12px;
        padding: 0.6rem 1rem !important;
        margin-bottom: 4px;
        transition: all 0.25s cubic-bezier(.4,0,.2,1);
        color: #94a3b8 !important;
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(78,205,196,0.08);
        border-color: rgba(78,205,196,0.2);
        color: #e2e8f0 !important;
        transform: translateX(3px);
    }
    div[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
    div[data-testid="stSidebar"] div[role="radiogroup"] label[aria-checked="true"] {
        background: linear-gradient(135deg, rgba(78,205,196,0.15) 0%, rgba(69,183,209,0.1) 100%) !important;
        border-color: rgba(78,205,196,0.35) !important;
        color: #4ECDC4 !important;
        box-shadow: 0 0 20px rgba(78,205,196,0.08);
    }

    /* ===== KPI METRIC CARDS ===== */
    div[data-testid="metric-container"] {
        background: linear-gradient(145deg, rgba(15,23,42,0.9) 0%, rgba(15,23,42,0.6) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        padding: 1.6rem 1.4rem;
        border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.04);
        box-shadow: 0 4px 24px rgba(0,0,0,0.15), inset 0 1px 0 rgba(255,255,255,0.03);
        transition: all 0.35s cubic-bezier(.4,0,.2,1);
        position: relative;
        overflow: hidden;
    }
    div[data-testid="metric-container"]::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #4ECDC4, #45B7D1, #667eea);
        opacity: 0;
        transition: opacity 0.35s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-6px);
        box-shadow: 0 20px 40px rgba(0,0,0,0.3), 0 0 30px rgba(78,205,196,0.06);
        border-color: rgba(78,205,196,0.15);
    }
    div[data-testid="metric-container"]:hover::before {
        opacity: 1;
    }
    div[data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(135deg, #ffffff 0%, #cbd5e1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.03em;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        color: #cbd5e1 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
        font-weight: 600 !important;
    }

    /* ===== PAGE TITLE GRADIENT ===== */
    .page-title {
        font-size: 2.8rem;
        font-weight: 900;
        background: linear-gradient(135deg, #4ECDC4 0%, #45B7D1 40%, #667eea 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: -0.03em;
        line-height: 1.1;
    }
    .page-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        font-weight: 400;
        margin-bottom: 2rem;
        letter-spacing: 0.02em;
    }

    /* ===== SECTION HEADERS ===== */
    .section-header {
        font-size: 1.6rem;
        font-weight: 800;
        color: #e2e8f0;
        margin-top: 2.5rem;
        margin-bottom: 1rem;
        padding-bottom: 0.8rem;
        border-bottom: 2px solid rgba(78,205,196,0.15);
        letter-spacing: -0.02em;
    }
    h1, h2, h3, .stSubheader {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
    }

    /* ===== GLASSMORPHIC PANELS ===== */
    .glass-panel {
        background: linear-gradient(145deg, rgba(15,23,42,0.7) 0%, rgba(15,23,42,0.4) 100%);
        backdrop-filter: blur(16px);
        border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.04);
        padding: 2rem;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.12);
    }

    /* ===== STATUS BADGES ===== */
    .status-ok {
        display: inline-block;
        background: linear-gradient(135deg, rgba(46,204,113,0.15) 0%, rgba(46,204,113,0.05) 100%);
        border: 1px solid rgba(46,204,113,0.25);
        color: #2ECC71;
        padding: 0.5rem 1.2rem;
        border-radius: 100px;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
    }
    .status-warn {
        display: inline-block;
        background: linear-gradient(135deg, rgba(231,76,60,0.15) 0%, rgba(231,76,60,0.05) 100%);
        border: 1px solid rgba(231,76,60,0.25);
        color: #E74C3C;
        padding: 0.5rem 1.2rem;
        border-radius: 100px;
        font-weight: 700;
        font-size: 0.95rem;
    }

    /* ===== INSIGHT CARDS ===== */
    .insight-card {
        background: linear-gradient(145deg, rgba(15,23,42,0.8) 0%, rgba(30,41,59,0.6) 100%);
        border-radius: 16px;
        border-left: 4px solid;
        padding: 1.6rem;
        margin: 1rem 0;
        color: #cbd5e1;
        line-height: 1.7;
        box-shadow: 0 4px 16px rgba(0,0,0,0.1);
        transition: transform 0.2s ease;
    }
    .insight-card:hover {
        transform: translateX(4px);
    }
    .insight-card.teal { border-left-color: #4ECDC4; }
    .insight-card.blue { border-left-color: #45B7D1; }
    .insight-card.purple { border-left-color: #667eea; }
    .insight-card.orange { border-left-color: #F59E0B; }
    .insight-card.red { border-left-color: #EF4444; }

    .insight-card h4 {
        color: #f1f5f9 !important;
        margin-bottom: 0.5rem;
        font-weight: 700;
    }

    /* ===== TABS ===== */
    button[role="tab"] {
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        color: #94a3b8 !important;
        border-radius: 8px 8px 0 0 !important;
        transition: all 0.2s ease;
    }
    button[role="tab"]:hover {
        color: #e2e8f0 !important;
        background: rgba(78,205,196,0.05);
    }
    button[aria-selected="true"] {
        color: #4ECDC4 !important;
        font-weight: 700 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #4ECDC4 !important;
    }

    /* ===== EXPANDER ===== */
    div[data-testid="stExpander"] {
        background: rgba(15,23,42,0.6) !important;
        border: 1px solid rgba(78,205,196,0.1) !important;
        border-radius: 16px !important;
        margin-bottom: 0.8rem;
    }
    div[data-testid="stExpander"] > details > summary {
        padding-top: 0.5rem;
        padding-bottom: 0.5rem;
    }
    div[data-testid="stExpander"] > details > summary p {
        font-weight: 700 !important;
        font-size: 1.1rem !important;
        color: #4ECDC4 !important;
    }
    div[data-testid="stExpander"] details {
        border: none !important;
        background: transparent !important;
    }

    /* ===== DIVIDERS ===== */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(78,205,196,0.2), transparent);
        margin: 2rem 0;
    }

    /* ===== DATAFRAME ===== */
    .stDataFrame {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* ===== PLOTLY CHART WRAPPER ===== */
    div[data-testid="stPlotlyChart"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.03);
        box-shadow: 0 4px 24px rgba(0,0,0,0.1);
    }

    /* ===== ALERT BOXES ===== */
    div[data-testid="stAlert"] {
        border-radius: 16px !important;
        border: none !important;
        font-weight: 500;
    }

    /* ===== SPINNER ===== */
    .stSpinner > div {
        border-top-color: #4ECDC4 !important;
    }
</style>
""", unsafe_allow_html=True)

# Plotly shared layout template for consistent gorgeous charts
CHART_LAYOUT = dict(
    template='plotly_dark',
    paper_bgcolor='rgba(10,14,26,0.95)',
    plot_bgcolor='rgba(10,14,26,0.95)',
    font=dict(family='Inter, sans-serif', color='#cbd5e1'),
    title_font=dict(size=18, color='#f1f5f9', family='Inter, sans-serif'),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#cbd5e1')),
    xaxis=dict(
        gridcolor='rgba(255,255,255,0.07)',
        zerolinecolor='rgba(255,255,255,0.1)',
        tickfont=dict(color='#94a3b8'),
    ),
    yaxis=dict(
        gridcolor='rgba(255,255,255,0.07)',
        zerolinecolor='rgba(255,255,255,0.1)',
        tickfont=dict(color='#94a3b8'),
    ),
    hoverlabel=dict(
        bgcolor='#1e293b',
        bordercolor='rgba(78,205,196,0.4)',
        font=dict(color='#f1f5f9', family='Inter'),
    ),
)


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data(ttl=3600)
def load_data():
    """Load and process data with caching."""
    csv_path = str(Path(__file__).parent.parent /
                   'HHS_Unaccompanied_Alien_Children_Program.csv')
    df, report = load_and_process(csv_path)
    df = compute_all_metrics(df)
    df = compute_all_pressure_metrics(df)
    forecasts = run_system_forecasts(df, periods=90)
    return df, report, forecasts


def filter_by_date(df, start_date, end_date):
    """Filter dataframe by date range."""
    mask = (df['Date'] >= pd.Timestamp(start_date)) & \
           (df['Date'] <= pd.Timestamp(end_date))
    return df[mask].copy()


# ============================================================
# PAGE: DASHBOARD OVERVIEW
# ============================================================
def page_overview(df, kpis, forecasts):
    st.markdown('<p class="page-title">Dashboard Overview</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Real-time system health snapshot across CBP and HHS</p>', unsafe_allow_html=True)

    # -- Row 1: Primary KPIs --
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Under Care", f"{int(kpis['total_under_care']):,}",
                  delta=f"{int(kpis['net_intake_pressure']):+d} net today")
    with c2:
        st.metric("CBP Custody", f"{int(kpis['latest_cbp_custody']):,}")
    with c3:
        st.metric("HHS Care", f"{int(kpis['latest_hhs_care']):,}")
    with c4:
        st.metric("Capacity Usage",
                  f"{kpis['capacity_utilization_pct']:.1f}%",
                  delta=f"Peak: {int(kpis['peak_system_load']):,}")

    # -- Row 2: Operational KPIs --
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.metric("Volatility Index", f"{kpis['care_load_volatility']:.3f}")
    with c6:
        st.metric("Backlog Rate", f"{kpis['backlog_accumulation_rate']:.1f}/day")
    with c7:
        st.metric("Discharge Offset", f"{kpis['discharge_offset_ratio']:.3f}")
    with c8:
        st.metric("30-Day Avg Load", f"{kpis['avg_system_load_30d']:,.0f}")

    # -- Forecast KPIs --
    if forecasts and 'Total System Load' in forecasts:
        fcst_sys = forecasts['Total System Load']['predicted_values']
        peak_pred = int(np.max(fcst_sys))
        net_intake_fcst = int(np.mean(np.diff(fcst_sys)))
        backlog_growth = int(fcst_sys[-1] - fcst_sys[0])
        hist_peak = int(df['total_system_load'].max())

        st.markdown('<p class="section-header">Forecasting Outlook (90-Day)</p>',
                    unsafe_allow_html=True)

        if peak_pred > hist_peak:
            st.markdown(f'<span class="status-warn">ALERT: Forecasted peak ({peak_pred:,}) exceeds historical max ({hist_peak:,})</span>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="status-ok">STABLE: Forecasted peak ({peak_pred:,}) within historical capacity ({hist_peak:,})</span>',
                        unsafe_allow_html=True)

        c9, c10, c11 = st.columns(3)
        with c9:
            st.metric("Predicted Peak Load", f"{peak_pred:,}")
        with c10:
            st.metric("Avg Daily Change", f"{net_intake_fcst:+d}/day")
        with c11:
            st.metric("90-Day Net Shift", f"{backlog_growth:+d}")

    # -- Quick System Load chart --
    st.markdown('<p class="section-header">System Load Trend</p>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['total_system_load'],
        name='Total System Load', fill='tonexty',
        line=dict(color='#4ECDC4', width=2),
        fillcolor='rgba(78,205,196,0.08)'))
    if 'total_system_load_7d_avg' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['total_system_load_7d_avg'],
            name='7-Day Average', line=dict(color='#667eea', width=2, dash='dot')))
    fig.update_layout(**CHART_LAYOUT, height=420, hovermode='x unified',
                      title='Total Children Under Government Care')
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE: SYSTEM LOAD
# ============================================================
def page_system_load(df):
    st.markdown('<p class="page-title">System Load & Heatmap</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Comprehensive load analysis with temporal heatmaps</p>', unsafe_allow_html=True)

    # Stacked area chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['cbp_custody'],
        name='CBP Custody', stackgroup='one',
        line=dict(width=0), fillcolor='rgba(255,107,107,0.4)'))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['hhs_care'],
        name='HHS Care', stackgroup='one',
        line=dict(width=0), fillcolor='rgba(78,205,196,0.4)'))
    fig.update_layout(**CHART_LAYOUT, height=450, hovermode='x unified',
                      title='System Load Breakdown (Stacked)')
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap
    st.markdown('<p class="section-header">Monthly Load Heatmap</p>', unsafe_allow_html=True)
    fig2 = plotly_monthly_heatmap(df)
    fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                       font=dict(family='Inter', color='#94a3b8'))
    st.plotly_chart(fig2, use_container_width=True)


# ============================================================
# PAGE: CBP vs HHS
# ============================================================
def page_cbp_vs_hhs(df):
    st.markdown('<p class="page-title">CBP vs HHS Flow Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Comparing custody intake, transfers, and discharge pipelines</p>', unsafe_allow_html=True)

    fig = plotly_cbp_vs_hhs(df)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(family='Inter', color='#94a3b8'))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">CBP Pipeline</p>', unsafe_allow_html=True)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=df['Date'], y=df['cbp_apprehended'],
            name='Apprehended', fill='tozeroy',
            line=dict(color='#FF6B6B', width=1.5),
            fillcolor='rgba(255,107,107,0.1)'))
        fig1.add_trace(go.Scatter(x=df['Date'], y=df['cbp_transferred'],
            name='Transferred Out', fill='tozeroy',
            line=dict(color='#45B7D1', width=1.5),
            fillcolor='rgba(69,183,209,0.1)'))
        fig1.update_layout(**CHART_LAYOUT, height=380, title='Apprehended vs Transferred')
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.markdown('<p class="section-header">HHS Pipeline</p>', unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df['Date'], y=df['cbp_transferred'],
            name='Into HHS', fill='tozeroy',
            line=dict(color='#4ECDC4', width=1.5),
            fillcolor='rgba(78,205,196,0.1)'))
        fig2.add_trace(go.Scatter(x=df['Date'], y=df['hhs_discharged'],
            name='Discharged', fill='tozeroy',
            line=dict(color='#2ECC71', width=1.5),
            fillcolor='rgba(46,204,113,0.1)'))
        fig2.update_layout(**CHART_LAYOUT, height=380, title='Intake vs Discharge')
        st.plotly_chart(fig2, use_container_width=True)


# ============================================================
# PAGE: NET INTAKE
# ============================================================
def page_net_intake(df):
    st.markdown('<p class="page-title">Net Intake Pressure</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Daily flow balance - positive means system is growing</p>', unsafe_allow_html=True)

    colors = ['rgba(239,68,68,0.7)' if v > 0 else 'rgba(46,204,113,0.7)'
              for v in df['net_daily_intake']]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df['Date'], y=df['net_daily_intake'],
        marker_color=colors, name='Daily Net Intake'))
    if 'net_daily_intake_7d_avg' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'],
            y=df['net_daily_intake_7d_avg'],
            name='7-Day Average', line=dict(color='#F59E0B', width=2.5)))
    fig.add_hline(y=0, line_dash='dash', line_color='rgba(255,255,255,0.15)')
    fig.update_layout(**CHART_LAYOUT, height=500, hovermode='x unified',
                      title='Net Daily Intake (Red = Growing | Green = Shrinking)')
    st.plotly_chart(fig, use_container_width=True)

    # Summary stats
    pos_days = (df['net_daily_intake'] > 0).sum()
    neg_days = (df['net_daily_intake'] < 0).sum()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Days Net Positive", f"{pos_days}", delta="System growing")
    with col2:
        st.metric("Days Net Negative", f"{neg_days}", delta="System shrinking")
    with col3:
        st.metric("Current Avg (30d)", f"{df['net_daily_intake'].tail(30).mean():.1f}/day")


# ============================================================
# PAGE: STRESS & VOLATILITY
# ============================================================
def page_stress(df):
    st.markdown('<p class="page-title">Stress & Volatility Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Detecting capacity strain, backlog pressure, and discharge efficiency</p>', unsafe_allow_html=True)

    fig = plotly_capacity_stress(df)
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(family='Inter', color='#94a3b8'))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<p class="section-header">Care Load Volatility</p>', unsafe_allow_html=True)
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=df['Date'], y=df['clvi'],
            fill='tozeroy', line=dict(color='#F59E0B', width=1.5),
            fillcolor='rgba(245,158,11,0.08)'))
        fig1.update_layout(**CHART_LAYOUT, height=280)
        fig1.update_layout(margin=dict(t=20,b=20,l=40,r=10))
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.markdown('<p class="section-header">Backlog Accumulation</p>', unsafe_allow_html=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=df['Date'], y=df['bar'],
            fill='tozeroy', line=dict(color='#EF4444', width=1.5),
            fillcolor='rgba(239,68,68,0.08)'))
        fig2.update_layout(**CHART_LAYOUT, height=280)
        fig2.update_layout(margin=dict(t=20,b=20,l=40,r=10))
        st.plotly_chart(fig2, use_container_width=True)

    with col3:
        st.markdown('<p class="section-header">Discharge Offset Ratio</p>', unsafe_allow_html=True)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=df['Date'], y=df['dor'],
            line=dict(color='#4ECDC4', width=1.5)))
        fig3.add_hline(y=1.0, line_dash='dash', line_color='rgba(46,204,113,0.5)',
                       annotation_text="Balance", annotation_font_color="#2ECC71")
        fig3.update_layout(**CHART_LAYOUT, height=280)
        fig3.update_layout(margin=dict(t=20,b=20,l=40,r=10))
        st.plotly_chart(fig3, use_container_width=True)


# ============================================================
# PAGE: FORECAST
# ============================================================
def page_forecast(df, forecasts):
    st.markdown('<p class="page-title">Future Capacity Forecast</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">90-day ARIMA projections with confidence intervals</p>', unsafe_allow_html=True)

    if not forecasts or 'Total System Load' not in forecasts:
        st.warning("Forecast data not available.")
        return

    fcst_sys = forecasts['Total System Load']['predicted_values']
    peak_pred = int(np.max(fcst_sys))
    hist_peak = int(df['total_system_load'].max())

    if peak_pred > hist_peak:
        st.markdown(f'<span class="status-warn">CAPACITY ALERT: Predicted peak {peak_pred:,} exceeds historical max {hist_peak:,}</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<span class="status-ok">SYSTEM STABLE: Predicted peak {peak_pred:,} is within capacity ({hist_peak:,})</span>',
                    unsafe_allow_html=True)

    st.markdown("")

    tabs = st.tabs(["Total System Load", "CBP Custody", "HHS Care"])
    mapping = [
        ("Total System Load", "total_system_load", "#667eea"),
        ("CBP Custody Load", "cbp_custody", "#FF6B6B"),
        ("HHS Care Load", "hhs_care", "#4ECDC4")
    ]

    for tab, (target, hist_col, color) in zip(tabs, mapping):
        with tab:
            if target in forecasts:
                r = forecasts[target]
                fc_df = r['forecast_dataframe']
                fig = go.Figure()

                # Historical
                fig.add_trace(go.Scatter(x=df['Date'], y=df[hist_col],
                    name='Historical', mode='lines',
                    line=dict(color=color, width=2)))
                # Forecast
                fig.add_trace(go.Scatter(x=fc_df['Date'], y=fc_df['predicted_mean'],
                    name=f'Forecast ({r["method"]})', mode='lines',
                    line=dict(color='#F59E0B', width=2.5, dash='dash')))
                # Confidence band
                fig.add_trace(go.Scatter(
                    x=pd.concat([fc_df['Date'], fc_df['Date'][::-1]]),
                    y=np.concatenate([fc_df['upper_ci'], fc_df['lower_ci'][::-1]]),
                    fill='toself', fillcolor='rgba(245,158,11,0.08)',
                    line=dict(color='rgba(245,158,11,0)'),
                    name='95% Confidence'))

                fig.update_layout(**CHART_LAYOUT, height=480, hovermode='x unified',
                                  title=f'90-Day Projection: {target}')
                st.plotly_chart(fig, use_container_width=True)

                if r.get('prophet_dataframe') is not None:
                    st.info("Prophet model alternative is also available for cross-validation.")

    # ARIMA model details
    st.markdown('<p class="section-header">ARIMA Model Diagnostics</p>',
                unsafe_allow_html=True)
    with st.spinner("Running diagnostics..."):
        results = run_all_forecasts(df, forecast_days=90)
    tabs2 = st.tabs(["CBP Custody", "HHS Care", "Total System Load"])
    targets2 = ['cbp_custody', 'hhs_care', 'total_system_load']
    for tab, target in zip(tabs2, targets2):
        with tab:
            fig = plot_forecast(results, target)
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                              font=dict(family='Inter', color='#94a3b8'))
            st.plotly_chart(fig, use_container_width=True)
            r = results[target]
            c1, c2, c3 = st.columns(3)
            with c1:
                stat_info = r['stationarity']
                st.markdown(f"**ADF p-value:** `{stat_info['p_value']}`")
                status = "Stationary" if stat_info['is_stationary'] else "Non-Stationary"
                st.markdown(f"**Series:** {status}")
            with c2:
                if r['arima'].get('success'):
                    st.markdown(f"**ARIMA Order:** `{r['arima']['order']}`")
                    st.markdown(f"**AIC:** `{r['arima']['aic']}`")
            with c3:
                if r['prophet'].get('success'):
                    st.markdown("**Prophet:** Available")
                else:
                    st.markdown(f"**Prophet:** {r['prophet'].get('error','N/A')}")


# ============================================================
# PAGE: DATA EXPLORER
# ============================================================
def page_data_explorer(df):
    st.markdown('<p class="page-title">Data Explorer</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Browse, filter, and export the processed dataset</p>', unsafe_allow_html=True)

    cols = st.multiselect("Select columns to display", df.columns.tolist(),
        default=['Date', 'cbp_custody', 'hhs_care', 'total_system_load',
                 'net_daily_intake'])

    st.dataframe(df[cols].tail(100), use_container_width=True, height=500)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Columns Available", f"{len(df.columns)}")


# ============================================================
# PAGE: POLICY INSIGHTS
# ============================================================
def page_insights():
    st.markdown('<p class="page-title">Policy Insights & Recommendations</p>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Data-driven recommendations for healthcare staffing, shelter planning, and monitoring</p>', unsafe_allow_html=True)

    st.markdown("""
    <div class="insight-card teal">
        <h4>1. System Capacity Strain Periods</h4>
        The dataset reveals significant capacity pressure during early 2024 (Feb-Mar),
        when total system load peaked above 9,000 children. CBP custody numbers showed
        dramatic spikes correlating with seasonal migration patterns.
    </div>
    <div class="insight-card blue">
        <h4>2. Intake vs Discharge Balance</h4>
        During 2024, discharge rates largely kept pace with intake, with the Discharge
        Offset Ratio hovering near 1.0. In 2025, as overall numbers declined, the ratio
        shifted above 1.0, indicating the system was actively reducing its backlog.
    </div>
    <div class="insight-card purple">
        <h4>3. Backlog Accumulation Evidence</h4>
        The cumulative backlog indicator shows sustained growth throughout 2023-2024,
        with the steepest accumulation in Q1 2024. The rate of accumulation slowed
        significantly in H2 2025.
    </div>
    <div class="insight-card orange">
        <h4>4. System Stability Assessment</h4>
        The Care Load Volatility Index was highest during periods of rapid policy change
        and seasonal surges. Current (late 2025) volatility is at its lowest, suggesting
        the system has stabilized at a lower equilibrium.
    </div>
    <div class="insight-card red">
        <h4>5. Healthcare Infrastructure Risks</h4>
        Peak loads of 9,000+ total children strain shelter capacity, medical staffing,
        and case management resources. Even at current reduced levels (~2,500), sustained
        care requires consistent staffing and resource allocation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<p class="section-header">Recommendations</p>', unsafe_allow_html=True)

    with st.expander("Healthcare Staffing", expanded=True):
        st.markdown("""
- Maintain flexible staffing models that scale with **14-day rolling average** load predictions.
- Pre-position medical teams when the system load 7-day average exceeds the **75th percentile** threshold.
        """)

    with st.expander("Shelter Expansion"):
        st.markdown("""
- Capacity planning should target **120% of peak historical load** to provide surge buffer.
- Regional distribution of shelters should be based on CBP transfer patterns.
        """)

    with st.expander("Policy Intervention"):
        st.markdown("""
- Implement early warning triggers based on the Care Load Volatility Index exceeding **2.0 standard deviations**.
- Establish discharge acceleration protocols when the Discharge Offset Ratio falls below **0.8 for 14+ consecutive days**.
        """)

    with st.expander("Data Monitoring Improvements"):
        st.markdown("""
- Transition to daily reporting without weekend gaps to improve forecasting accuracy.
- Add granular data on medical needs, age cohorts, and shelter utilization rates.
- Implement real-time dashboard monitoring with automated alerts.
        """)


# ============================================================
# MAIN APP
# ============================================================
def main():
    # ---- Sidebar ----
    st.sidebar.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
        <span style="font-size:2.5rem;">🏥</span>
        <p style="font-size:1.3rem; font-weight:800; margin:0.5rem 0 0 0;
                  background: linear-gradient(135deg, #4ECDC4, #45B7D1);
                  -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            UAC Analytics
        </p>
        <p style="font-size:0.75rem; color:#64748b; margin:0; letter-spacing:0.1em; text-transform:uppercase;">
            System Capacity & Care Load
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.sidebar.markdown("---")

    # Load data
    df, quality_report, forecasts = load_data()
    kpis = get_kpi_summary(df)

    # Sidebar controls
    st.sidebar.markdown("### Date Range")
    min_date = df['Date'].min().date()
    max_date = df['Date'].max().date()
    start_date = st.sidebar.date_input("From", min_date, min_value=min_date,
                                        max_value=max_date)
    end_date = st.sidebar.date_input("To", max_date, min_value=min_date,
                                      max_value=max_date)

    st.sidebar.markdown("---")

    # Navigation
    st.sidebar.markdown("### Navigate")
    pages = {
        "Dashboard Overview": "overview",
        "System Load & Heatmap": "system_load",
        "CBP vs HHS Flow": "cbp_hhs",
        "Net Intake Pressure": "net_intake",
        "Stress & Volatility": "stress",
        "Future Capacity Forecast": "forecast",
        "Data Explorer": "data_explorer",
        "Policy Insights": "insights",
    }
    navigation = st.sidebar.radio("", list(pages.keys()), label_visibility="collapsed")

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**{len(df):,}** data points loaded")
    st.sidebar.markdown(f"{min_date} to {max_date}")
    st.sidebar.markdown(f"Updated: `{kpis['latest_date']}`")

    # Filter data
    df_filtered = filter_by_date(df, start_date, end_date)

    if len(df_filtered) == 0:
        st.error("No data in selected date range.")
        return

    kpis_filtered = get_kpi_summary(df_filtered)

    # Route to page
    page_key = pages[navigation]
    if page_key == "overview":
        page_overview(df_filtered, kpis_filtered, forecasts)
    elif page_key == "system_load":
        page_system_load(df_filtered)
    elif page_key == "cbp_hhs":
        page_cbp_vs_hhs(df_filtered)
    elif page_key == "net_intake":
        page_net_intake(df_filtered)
    elif page_key == "stress":
        page_stress(df_filtered)
    elif page_key == "forecast":
        page_forecast(df_filtered, forecasts)
    elif page_key == "data_explorer":
        page_data_explorer(df_filtered)
    elif page_key == "insights":
        page_insights()


if __name__ == '__main__':
    main()
