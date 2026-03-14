"""
==========================================================================
EXPLORATORY DATA ANALYSIS MODULE
==========================================================================
Generates professional matplotlib and plotly visualizations for
UAC program analysis.
==========================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({'figure.figsize':(14,6),'font.size':11,'figure.dpi':100})

COLORS = {
    'cbp':'#FF6B6B','hhs':'#4ECDC4','system':'#45B7D1',
    'intake':'#96CEB4','backlog':'#FFEAA7','danger':'#E74C3C',
    'safe':'#2ECC71','neutral':'#95A5A6',
}

def save_fig(fig, name, output_dir=None):
    if output_dir is None:
        output_dir = str(Path(__file__).parent.parent / 'analysis' / 'figures')
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(str(Path(output_dir) / f"{name}.png"), bbox_inches='tight')
    plt.close(fig)

def plot_cbp_custody_trend(df, output_dir=None):
    fig, ax = plt.subplots(figsize=(16,6))
    ax.fill_between(df['Date'], df['cbp_custody'], alpha=0.3, color=COLORS['cbp'])
    ax.plot(df['Date'], df['cbp_custody'], color=COLORS['cbp'], lw=0.8, alpha=0.6, label='Daily')
    if 'cbp_custody_7d_avg' in df.columns:
        ax.plot(df['Date'], df['cbp_custody_7d_avg'], color=COLORS['danger'], lw=2, label='7-Day Avg')
    ax.set_title('Daily Children in CBP Custody', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date'); ax.set_ylabel('Number of Children'); ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(); plt.tight_layout()
    save_fig(fig, 'cbp_custody_trend', output_dir)

def plot_hhs_care_trend(df, output_dir=None):
    fig, ax = plt.subplots(figsize=(16,6))
    ax.fill_between(df['Date'], df['hhs_care'], alpha=0.3, color=COLORS['hhs'])
    ax.plot(df['Date'], df['hhs_care'], color=COLORS['hhs'], lw=0.8, alpha=0.6, label='Daily')
    if 'hhs_care_7d_avg' in df.columns:
        ax.plot(df['Date'], df['hhs_care_7d_avg'], color='#2C3E50', lw=2, label='7-Day Avg')
    ax.set_title('Children in HHS Care Over Time', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date'); ax.set_ylabel('Number of Children'); ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(); plt.tight_layout()
    save_fig(fig, 'hhs_care_trend', output_dir)

def plot_total_system_load(df, output_dir=None):
    fig, ax = plt.subplots(figsize=(16,7))
    ax.stackplot(df['Date'], df['cbp_custody'], df['hhs_care'],
                 labels=['CBP Custody','HHS Care'], colors=[COLORS['cbp'],COLORS['hhs']], alpha=0.7)
    ax.plot(df['Date'], df['total_system_load'], color='#2C3E50', lw=2, label='Total')
    ax.set_title('Total System Load - CBP + HHS', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date'); ax.set_ylabel('Children'); ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(); plt.tight_layout()
    save_fig(fig, 'total_system_load', output_dir)

def plot_net_intake_pressure(df, output_dir=None):
    fig, ax = plt.subplots(figsize=(16,6))
    colors = ['#E74C3C' if v > 0 else '#2ECC71' for v in df['net_daily_intake']]
    ax.bar(df['Date'], df['net_daily_intake'], color=colors, alpha=0.6, width=1)
    if 'net_daily_intake_7d_avg' in df.columns:
        ax.plot(df['Date'], df['net_daily_intake_7d_avg'], color='#2C3E50', lw=2, label='7-Day Avg')
    ax.axhline(y=0, color='black', lw=0.5)
    ax.set_title('Net Daily Intake Pressure', fontsize=16, fontweight='bold')
    ax.set_xlabel('Date'); ax.set_ylabel('Net Children'); ax.legend()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(); plt.tight_layout()
    save_fig(fig, 'net_intake_pressure', output_dir)

def plot_monthly_trends(df_monthly, output_dir=None):
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes[0,0].bar(df_monthly['Month'], df_monthly['Avg System Load'], color=COLORS['system'], alpha=0.8)
    axes[0,0].set_title('Monthly Avg System Load', fontweight='bold')
    axes[0,0].tick_params(axis='x', rotation=45)
    axes[0,1].bar(df_monthly['Month'], df_monthly['Total CBP Apprehended'], color=COLORS['cbp'], alpha=0.8)
    axes[0,1].set_title('Monthly Total CBP Apprehensions', fontweight='bold')
    axes[0,1].tick_params(axis='x', rotation=45)
    c = ['#E74C3C' if v>0 else '#2ECC71' for v in df_monthly['Net Monthly Intake']]
    axes[1,0].bar(df_monthly['Month'], df_monthly['Net Monthly Intake'], color=c, alpha=0.8)
    axes[1,0].axhline(y=0, color='black', lw=0.5)
    axes[1,0].set_title('Monthly Net Intake', fontweight='bold')
    axes[1,0].tick_params(axis='x', rotation=45)
    axes[1,1].bar(df_monthly['Month'], df_monthly['Total HHS Discharged'], color=COLORS['safe'], alpha=0.8)
    axes[1,1].set_title('Monthly Total HHS Discharges', fontweight='bold')
    axes[1,1].tick_params(axis='x', rotation=45)
    plt.suptitle('Monthly Aggregated Trends', fontsize=18, fontweight='bold')
    plt.tight_layout(); save_fig(fig, 'monthly_trends', output_dir)

def plot_rolling_stress(df, output_dir=None):
    fig, axes = plt.subplots(2, 1, figsize=(16,10), sharex=True)
    axes[0].plot(df['Date'], df['total_system_load'], alpha=0.3, color='gray', lw=0.5, label='Daily')
    if 'total_system_load_7d_avg' in df.columns:
        axes[0].plot(df['Date'], df['total_system_load_7d_avg'], color=COLORS['system'], lw=2, label='7d Avg')
    if 'total_system_load_14d_avg' in df.columns:
        axes[0].plot(df['Date'], df['total_system_load_14d_avg'], color=COLORS['danger'], lw=2, label='14d Avg')
        thr = df['total_system_load_14d_avg'].quantile(0.75)
        mask = df['total_system_load_14d_avg'] > thr
        axes[0].fill_between(df['Date'], df['total_system_load'].min(), df['total_system_load'].max(),
                             where=mask, alpha=0.1, color='red', label=f'Stress >P75')
    axes[0].set_title('System Load + Stress Detection', fontweight='bold'); axes[0].legend()
    if 'net_daily_intake_7d_avg' in df.columns:
        axes[1].plot(df['Date'], df['net_daily_intake_7d_avg'], color=COLORS['intake'], lw=2, label='7d Avg')
    axes[1].axhline(y=0, color='black', lw=1, ls='--')
    axes[1].set_title('Net Intake Rolling Avg', fontweight='bold'); axes[1].legend()
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.autofmt_xdate(); plt.tight_layout()
    save_fig(fig, 'rolling_stress_periods', output_dir)

def plot_correlation_heatmap(df, output_dir=None):
    fig, ax = plt.subplots(figsize=(10,8))
    cols = ['cbp_apprehended','cbp_custody','cbp_transferred','hhs_care','hhs_discharged',
            'total_system_load','net_daily_intake']
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0, square=True, lw=0.5, ax=ax)
    ax.set_title('Correlation Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout(); save_fig(fig, 'correlation_heatmap', output_dir)

# =========================================================================
# PLOTLY INTERACTIVE
# =========================================================================

def plotly_system_load_overview(df):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
        subplot_titles=('Total System Load','Net Daily Intake'),
        vertical_spacing=0.12, row_heights=[0.6,0.4])
    fig.add_trace(go.Scatter(x=df['Date'], y=df['hhs_care'], fill='tozeroy',
        name='HHS Care', fillcolor='rgba(78,205,196,0.4)',
        line=dict(color='#4ECDC4',width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['Date'], y=df['total_system_load'], fill='tonexty',
        name='CBP Custody (stacked)', fillcolor='rgba(255,107,107,0.4)',
        line=dict(color='#FF6B6B',width=1)), row=1, col=1)
    if 'total_system_load_7d_avg' in df.columns:
        fig.add_trace(go.Scatter(x=df['Date'], y=df['total_system_load_7d_avg'],
            name='7-Day Avg', line=dict(color='#2C3E50',width=2.5,dash='dash')), row=1, col=1)
    c = ['#E74C3C' if v>0 else '#2ECC71' for v in df['net_daily_intake']]
    fig.add_trace(go.Bar(x=df['Date'], y=df['net_daily_intake'],
        name='Net Intake', marker_color=c, opacity=0.7), row=2, col=1)
    fig.update_layout(height=700, title_text='System Capacity & Care Load',
        title_font_size=20, template='plotly_dark', hovermode='x unified')
    return fig

def plotly_cbp_vs_hhs(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['Date'], y=df['cbp_custody'], name='CBP Custody',
        line=dict(color=COLORS['cbp'],width=2), fill='tozeroy', fillcolor='rgba(255,107,107,0.15)'))
    fig.add_trace(go.Scatter(x=df['Date'], y=df['hhs_care'], name='HHS Care',
        line=dict(color=COLORS['hhs'],width=2), fill='tozeroy', fillcolor='rgba(78,205,196,0.15)'))
    fig.update_layout(title='CBP vs HHS Comparison', height=500, template='plotly_dark', hovermode='x unified')
    return fig

def plotly_capacity_stress(df):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
        subplot_titles=('Growth Rate %','Backlog Accumulation','Load Volatility'),
        vertical_spacing=0.08, row_heights=[0.33,0.33,0.33])
    fig.add_trace(go.Scatter(x=df['Date'], y=df['care_load_growth_rate'],
        name='Growth Rate', line=dict(color='#E67E22',width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df['Date'], y=df['backlog_indicator'],
        name='Backlog', fill='tozeroy', fillcolor='rgba(255,234,167,0.3)',
        line=dict(color='#F1C40F',width=2)), row=2, col=1)
    vol = df['total_system_load'].rolling(14, min_periods=1).std()
    fig.add_trace(go.Scatter(x=df['Date'], y=vol, name='Volatility',
        fill='tozeroy', fillcolor='rgba(231,76,60,0.2)',
        line=dict(color='#E74C3C',width=2)), row=3, col=1)
    fig.update_layout(height=800, title_text='System Pressure Detection',
        title_font_size=20, template='plotly_dark')
    return fig

def plotly_monthly_heatmap(df):
    t = df.copy()
    t['Year'] = t['Date'].dt.year; t['Month'] = t['Date'].dt.month
    piv = t.pivot_table(values='total_system_load', index='Year', columns='Month', aggfunc='mean').round(0)
    mnames = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig = go.Figure(data=go.Heatmap(z=piv.values,
        x=[mnames[int(m)-1] for m in piv.columns], y=piv.index.astype(str),
        colorscale='RdYlGn_r', text=piv.values.astype(int), texttemplate='%{text:,}',
        colorbar=dict(title='Avg Load')))
    fig.update_layout(title='Monthly Avg System Load Heatmap', height=350, template='plotly_dark')
    return fig

def generate_all_charts(df, df_monthly, output_dir=None):
    print("Generating EDA visualizations...")
    plot_cbp_custody_trend(df, output_dir); print("  [OK] CBP custody trend")
    plot_hhs_care_trend(df, output_dir); print("  [OK] HHS care trend")
    plot_total_system_load(df, output_dir); print("  [OK] Total system load")
    plot_net_intake_pressure(df, output_dir); print("  [OK] Net intake pressure")
    plot_monthly_trends(df_monthly, output_dir); print("  [OK] Monthly trends")
    plot_rolling_stress(df, output_dir); print("  [OK] Rolling stress")
    plot_correlation_heatmap(df, output_dir); print("  [OK] Correlation heatmap")
    print("All visualizations saved!")
