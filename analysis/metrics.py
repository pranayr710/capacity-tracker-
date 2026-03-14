"""
==========================================================================
DERIVED HEALTHCARE METRICS MODULE
==========================================================================
Computes all derived metrics including Total System Load, Net Daily Intake,
Care Load Growth Rate, Backlog Indicator, and rolling averages.
==========================================================================
"""

import pandas as pd
import numpy as np
from typing import Dict


def compute_total_system_load(df: pd.DataFrame) -> pd.DataFrame:
    """
    Total System Load = CBP Custody + HHS Care
    
    Represents the total number of children under government care/custody
    at any given time across both CBP and HHS systems.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with cbp_custody and hhs_care columns.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with 'total_system_load' column added.
    """
    df = df.copy()
    df['total_system_load'] = df['cbp_custody'] + df['hhs_care']
    return df


def compute_net_daily_intake(df: pd.DataFrame) -> pd.DataFrame:
    """
    Net Daily Intake = CBP Transferred Out - HHS Discharged
    
    Measures the daily net flow of children into the system.
    Positive values indicate more children entering HHS care than leaving;
    negative values suggest the system is reducing its load.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with cbp_transferred and hhs_discharged columns.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with 'net_daily_intake' column added.
    """
    df = df.copy()
    df['net_daily_intake'] = df['cbp_transferred'] - df['hhs_discharged']
    return df


def compute_care_load_growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Care Load Growth Rate = % change in Total System Load
    
    Tracks the daily percentage change in total system load, indicating 
    whether the system is expanding or contracting. Capped at ±100% to 
    handle edge cases with very small denominator values.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with total_system_load column.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with 'care_load_growth_rate' column added.
    """
    df = df.copy()
    df['care_load_growth_rate'] = df['total_system_load'].pct_change() * 100
    # Cap extreme values
    df['care_load_growth_rate'] = df['care_load_growth_rate'].clip(-100, 100)
    # Fill first row NaN
    df['care_load_growth_rate'] = df['care_load_growth_rate'].fillna(0)
    return df


def compute_backlog_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """
    Backlog Indicator = Cumulative sum of positive net daily intake
    
    Accumulates only positive net intake values over time, representing
    the growing backlog of children in the system. This metric only 
    increases, capturing the total accumulated excess intake.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with net_daily_intake column.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with 'backlog_indicator' column added.
    """
    df = df.copy()
    positive_intake = df['net_daily_intake'].clip(lower=0)
    df['backlog_indicator'] = positive_intake.cumsum()
    return df


def compute_rolling_averages(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 7-day and 14-day rolling averages for all key metrics
    to smooth out daily volatility and reveal underlying trends.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with all base metrics computed.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with rolling average columns added.
    """
    df = df.copy()
    
    # Columns to compute rolling averages for
    roll_cols = [
        'cbp_custody', 'hhs_care', 'total_system_load',
        'net_daily_intake', 'cbp_apprehended', 'cbp_transferred',
        'hhs_discharged'
    ]
    
    for col in roll_cols:
        if col in df.columns:
            # 7-day rolling average
            df[f'{col}_7d_avg'] = (
                df[col].rolling(window=7, min_periods=1).mean().round(1)
            )
            # 14-day rolling average
            df[f'{col}_14d_avg'] = (
                df[col].rolling(window=14, min_periods=1).mean().round(1)
            )
    
    return df


def compute_monthly_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate data at monthly level for trend analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Daily-level dataframe.
        
    Returns
    -------
    pd.DataFrame
        Monthly aggregated dataframe with mean and sum statistics.
    """
    df_monthly = df.set_index('Date').resample('ME').agg({
        'cbp_apprehended': 'sum',
        'cbp_custody': 'mean',
        'cbp_transferred': 'sum',
        'hhs_care': 'mean',
        'hhs_discharged': 'sum',
        'total_system_load': 'mean',
        'net_daily_intake': 'sum',
    }).round(1)
    
    df_monthly = df_monthly.reset_index()
    df_monthly.columns = [
        'Month', 'Total CBP Apprehended', 'Avg CBP Custody',
        'Total CBP Transferred', 'Avg HHS Care', 'Total HHS Discharged',
        'Avg System Load', 'Net Monthly Intake'
    ]
    
    return df_monthly


def compute_weekly_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate data at weekly level for granular trend analysis.
    
    Parameters
    ----------
    df : pd.DataFrame
        Daily-level dataframe.
        
    Returns
    -------
    pd.DataFrame
        Weekly aggregated dataframe.
    """
    df_weekly = df.set_index('Date').resample('W').agg({
        'cbp_apprehended': 'sum',
        'cbp_custody': 'mean',
        'cbp_transferred': 'sum',
        'hhs_care': 'mean',
        'hhs_discharged': 'sum',
        'total_system_load': 'mean',
        'net_daily_intake': 'sum',
    }).round(1)
    
    df_weekly = df_weekly.reset_index()
    return df_weekly


def compute_weekly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Requested function for weekly trends."""
    return compute_weekly_aggregates(df)


def compute_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Requested function for monthly trends."""
    return compute_monthly_aggregates(df)


def compute_all_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master function that computes all derived metrics in sequence.
    
    Parameters
    ----------
    df : pd.DataFrame
        Clean base dataframe from data_loader module.
        
    Returns
    -------
    pd.DataFrame
        Dataframe enriched with all computed metrics.
    """
    df = compute_total_system_load(df)
    df = compute_net_daily_intake(df)
    df = compute_care_load_growth_rate(df)
    df = compute_backlog_indicator(df)
    df = compute_rolling_averages(df)
    
    return df


def get_kpi_summary(df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute Key Performance Indicators for the dashboard.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with all metrics computed.
        
    Returns
    -------
    Dict[str, float]
        Dictionary of KPI values.
    """
    latest = df.iloc[-1]
    
    # Latest values
    total_under_care = latest['total_system_load']
    net_intake = latest['net_daily_intake']
    
    # Averages over last 30 reporting days
    last_30 = df.tail(30)
    avg_system_load = last_30['total_system_load'].mean()
    avg_net_intake = last_30['net_daily_intake'].mean()
    
    # Care Load Volatility Index: standard deviation of growth rate (last 30 days)
    volatility = last_30['care_load_growth_rate'].std()
    
    # Backlog Accumulation Rate: change in backlog over last 30 days
    backlog_change = (
        last_30['backlog_indicator'].iloc[-1] - last_30['backlog_indicator'].iloc[0]
    )
    backlog_rate = backlog_change / len(last_30)
    
    # Discharge Offset Ratio: ratio of total discharges to total transfers (last 30 days)
    total_transfers = last_30['cbp_transferred'].sum()
    total_discharges = last_30['hhs_discharged'].sum()
    discharge_ratio = (
        total_discharges / total_transfers if total_transfers > 0 else 0
    )
    
    # Peak system load
    peak_load = df['total_system_load'].max()
    peak_date = df.loc[df['total_system_load'].idxmax(), 'Date']
    
    # Current capacity utilization (current vs peak)
    capacity_util = (total_under_care / peak_load * 100) if peak_load > 0 else 0
    
    return {
        'total_under_care': total_under_care,
        'latest_cbp_custody': latest['cbp_custody'],
        'latest_hhs_care': latest['hhs_care'],
        'net_intake_pressure': net_intake,
        'avg_system_load_30d': round(avg_system_load, 1),
        'avg_net_intake_30d': round(avg_net_intake, 1),
        'care_load_volatility': round(volatility, 3),
        'backlog_accumulation_rate': round(backlog_rate, 1),
        'discharge_offset_ratio': round(discharge_ratio, 3),
        'peak_system_load': peak_load,
        'peak_date': peak_date.strftime('%Y-%m-%d'),
        'capacity_utilization_pct': round(capacity_util, 1),
        'latest_date': latest['Date'].strftime('%Y-%m-%d'),
    }


if __name__ == '__main__':
    from data.data_loader import load_and_process
    
    df, report = load_and_process()
    df = compute_all_metrics(df)
    
    print("Derived metrics columns:")
    print([col for col in df.columns if col not in ['Date']])
    
    print("\nKPI Summary:")
    kpis = get_kpi_summary(df)
    for key, value in kpis.items():
        print(f"  {key}: {value}")
