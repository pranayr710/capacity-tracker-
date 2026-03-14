"""
==========================================================================
SYSTEM PRESSURE DETECTION MODULE
==========================================================================
Identifies high-pressure windows, capacity relief periods, backlog
accumulation, and load volatility. Computes advanced stress metrics.
==========================================================================
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple


def compute_care_load_volatility_index(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Care Load Volatility Index (CLVI)
    
    Rolling standard deviation of daily percentage changes in total system load.
    Higher values indicate more erratic changes in system capacity — a sign of
    instability that complicates resource planning and staffing.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with care_load_growth_rate column.
    window : int
        Rolling window size (default 14 days).
        
    Returns
    -------
    pd.Series
        Volatility index values.
    """
    return df['care_load_growth_rate'].rolling(window, min_periods=1).std().round(3)


def compute_backlog_accumulation_rate(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Backlog Accumulation Rate (BAR)
    
    Rolling sum of positive net daily intake over a window. Measures how
    quickly the system is accumulating excess children beyond discharge
    capacity. Sustained high values signal that the system cannot discharge
    children fast enough to keep pace with new transfers.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with net_daily_intake column.
    window : int
        Rolling window size (default 14 days).
        
    Returns
    -------
    pd.Series
        Backlog accumulation rate values.
    """
    positive_intake = df['net_daily_intake'].clip(lower=0)
    return positive_intake.rolling(window, min_periods=1).sum().round(1)


def compute_discharge_offset_ratio(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """
    Discharge Offset Ratio (DOR)
    
    Rolling ratio of total discharges to total transfers over a window.
    Values > 1.0 mean the system is discharging more than it receives (net
    reduction). Values < 1.0 mean intake exceeds discharge (growing load).
    A value of exactly 1.0 indicates a balanced system.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with hhs_discharged and cbp_transferred columns.
    window : int
        Rolling window size (default 14 days).
        
    Returns
    -------
    pd.Series
        Discharge offset ratio values.
    """
    rolling_discharged = df['hhs_discharged'].rolling(window, min_periods=1).sum()
    rolling_transferred = df['cbp_transferred'].rolling(window, min_periods=1).sum()
    ratio = (rolling_discharged / rolling_transferred.replace(0, np.nan)).round(3)
    return ratio.fillna(0)


def detect_high_pressure_windows(df: pd.DataFrame,
                                  load_percentile: float = 0.75,
                                  min_consecutive: int = 5) -> List[Dict]:
    """
    Identify high-pressure windows where system load exceeds a threshold
    for a sustained period. Uses the 14-day rolling average to smooth
    out daily noise.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with total_system_load_14d_avg or total_system_load column.
    load_percentile : float
        Percentile threshold for "high pressure" (default 75th).
    min_consecutive : int
        Minimum consecutive days above threshold to qualify.
        
    Returns
    -------
    List[Dict]
        List of pressure window dictionaries with start, end, duration, avg_load.
    """
    col = 'total_system_load_14d_avg' if 'total_system_load_14d_avg' in df.columns else 'total_system_load'
    threshold = df[col].quantile(load_percentile)
    
    above = df[col] > threshold
    windows = []
    start_idx = None
    
    for i in range(len(above)):
        if above.iloc[i] and start_idx is None:
            start_idx = i
        elif not above.iloc[i] and start_idx is not None:
            duration = i - start_idx
            if duration >= min_consecutive:
                window_data = df.iloc[start_idx:i]
                windows.append({
                    'start_date': df.iloc[start_idx]['Date'],
                    'end_date': df.iloc[i-1]['Date'],
                    'duration_days': duration,
                    'avg_load': round(window_data['total_system_load'].mean(), 1),
                    'peak_load': window_data['total_system_load'].max(),
                    'avg_net_intake': round(window_data['net_daily_intake'].mean(), 1),
                })
            start_idx = None
    
    # Handle ongoing window at end of data
    if start_idx is not None:
        duration = len(above) - start_idx
        if duration >= min_consecutive:
            window_data = df.iloc[start_idx:]
            windows.append({
                'start_date': df.iloc[start_idx]['Date'],
                'end_date': df.iloc[-1]['Date'],
                'duration_days': duration,
                'avg_load': round(window_data['total_system_load'].mean(), 1),
                'peak_load': window_data['total_system_load'].max(),
                'avg_net_intake': round(window_data['net_daily_intake'].mean(), 1),
            })
    
    return windows


def detect_relief_periods(df: pd.DataFrame,
                           load_percentile: float = 0.25,
                           min_consecutive: int = 5) -> List[Dict]:
    """
    Identify capacity relief periods where system load drops below a
    low threshold for sustained duration.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with system load data.
    load_percentile : float
        Percentile threshold for "relief" (default 25th).
    min_consecutive : int
        Minimum consecutive days below threshold.
        
    Returns
    -------
    List[Dict]
        List of relief period dictionaries.
    """
    col = 'total_system_load_14d_avg' if 'total_system_load_14d_avg' in df.columns else 'total_system_load'
    threshold = df[col].quantile(load_percentile)
    
    below = df[col] < threshold
    periods = []
    start_idx = None
    
    for i in range(len(below)):
        if below.iloc[i] and start_idx is None:
            start_idx = i
        elif not below.iloc[i] and start_idx is not None:
            duration = i - start_idx
            if duration >= min_consecutive:
                window_data = df.iloc[start_idx:i]
                periods.append({
                    'start_date': df.iloc[start_idx]['Date'],
                    'end_date': df.iloc[i-1]['Date'],
                    'duration_days': duration,
                    'avg_load': round(window_data['total_system_load'].mean(), 1),
                    'min_load': window_data['total_system_load'].min(),
                })
            start_idx = None
    
    if start_idx is not None:
        duration = len(below) - start_idx
        if duration >= min_consecutive:
            window_data = df.iloc[start_idx:]
            periods.append({
                'start_date': df.iloc[start_idx]['Date'],
                'end_date': df.iloc[-1]['Date'],
                'duration_days': duration,
                'avg_load': round(window_data['total_system_load'].mean(), 1),
                'min_load': window_data['total_system_load'].min(),
            })
    
    return periods


def compute_all_pressure_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all pressure detection metrics and add as columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with all base metrics.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with pressure metric columns added.
    """
    df = df.copy()
    df['clvi'] = compute_care_load_volatility_index(df)
    df['bar'] = compute_backlog_accumulation_rate(df)
    df['dor'] = compute_discharge_offset_ratio(df)
    return df


def generate_pressure_report(df: pd.DataFrame) -> str:
    """
    Generate a formatted pressure analysis report.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with all pressure metrics computed.
        
    Returns
    -------
    str
        Formatted report string.
    """
    high_pressure = detect_high_pressure_windows(df)
    relief = detect_relief_periods(df)
    
    lines = [
        "=" * 70,
        "SYSTEM PRESSURE ANALYSIS REPORT",
        "=" * 70,
        f"\nHigh-Pressure Windows Detected: {len(high_pressure)}",
    ]
    
    for i, w in enumerate(high_pressure[:10], 1):
        lines.append(
            f"  {i}. {w['start_date'].strftime('%Y-%m-%d')} -> "
            f"{w['end_date'].strftime('%Y-%m-%d')} "
            f"({w['duration_days']}d, avg load: {w['avg_load']:,.0f}, "
            f"peak: {w['peak_load']:,})"
        )
    
    lines.append(f"\nCapacity Relief Periods Detected: {len(relief)}")
    for i, r in enumerate(relief[:10], 1):
        lines.append(
            f"  {i}. {r['start_date'].strftime('%Y-%m-%d')} -> "
            f"{r['end_date'].strftime('%Y-%m-%d')} "
            f"({r['duration_days']}d, avg load: {r['avg_load']:,.0f})"
        )
    
    # Current metrics summary
    latest = df.iloc[-1]
    lines.extend([
        f"\nCurrent Metrics (as of {latest['Date'].strftime('%Y-%m-%d')}):",
        f"  Care Load Volatility Index: {latest['clvi']:.3f}",
        f"  Backlog Accumulation Rate (14d): {latest['bar']:.1f}",
        f"  Discharge Offset Ratio (14d): {latest['dor']:.3f}",
        "",
        "METRIC EXPLANATIONS:",
        "-" * 50,
        "Care Load Volatility Index (CLVI):",
        "  Measures the erratic nature of system load changes.",
        "  High CLVI = unpredictable load swings, harder to plan.",
        "  Low CLVI  = stable, predictable load patterns.",
        "",
        "Backlog Accumulation Rate (BAR):",
        "  Sum of excess intake over a 14-day window.",
        "  High BAR = system accumulating children faster than discharging.",
        "  Low BAR  = system maintaining balance.",
        "",
        "Discharge Offset Ratio (DOR):",
        "  Ratio of discharges to incoming transfers.",
        "  DOR > 1.0 = system reducing load (discharging faster).",
        "  DOR < 1.0 = system growing (intake exceeds discharge).",
        "  DOR = 1.0 = perfectly balanced.",
        "=" * 70,
    ])
    
    return '\n'.join(lines)
