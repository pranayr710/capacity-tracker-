"""
==========================================================================
DATA LOADER & VALIDATION MODULE
==========================================================================
Handles loading, cleaning, and validating the HHS Unaccompanied Alien
Children Program dataset. Performs comprehensive data quality checks,
handles missing values, duplicates, and constraint validation.
==========================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')


# ---- Column name mapping for convenience ----
COLUMN_MAP = {
    'Children apprehended and placed in CBP custody*': 'cbp_apprehended',
    'Children in CBP custody': 'cbp_custody',
    'Children transferred out of CBP custody': 'cbp_transferred',
    'Children in HHS Care': 'hhs_care',
    'Children discharged from HHS Care': 'hhs_discharged'
}

# Shorter display names for charts
DISPLAY_NAMES = {
    'cbp_apprehended': 'CBP Apprehended',
    'cbp_custody': 'CBP Custody',
    'cbp_transferred': 'CBP Transferred Out',
    'hhs_care': 'HHS Care',
    'hhs_discharged': 'HHS Discharged'
}


def load_raw_data(filepath: str) -> pd.DataFrame:
    """
    Load the raw CSV file and perform initial type conversions.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
        
    Returns
    -------
    pd.DataFrame
        Raw dataframe with original column names.
    """
    df = pd.read_csv(filepath)
    
    # Drop completely empty rows (trailing rows in the CSV)
    df = df.dropna(how='all').reset_index(drop=True)
    
    # Drop rows where Date is NaN
    df = df.dropna(subset=['Date']).reset_index(drop=True)
    
    return df


def clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean numeric columns by removing commas and converting to integers.
    The CSV has values like "2,484" which need comma stripping.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe with string numeric columns.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with properly typed numeric columns.
    """
    numeric_cols = [col for col in df.columns if col != 'Date']
    
    for col in numeric_cols:
        # Convert to string first, strip quotes and commas
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(',', '', regex=False)
            .str.replace('"', '', regex=False)
            .str.strip()
        )
        # Convert to numeric, coerce errors to NaN
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the Date column to datetime format and sort chronologically.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with string Date column.
        
    Returns
    -------
    pd.DataFrame
        Dataframe sorted by date ascending.
    """
    df['Date'] = pd.to_datetime(df['Date'], format='mixed', dayfirst=False)
    df = df.sort_values('Date').reset_index(drop=True)
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename columns to shorter, code-friendly names.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with original column names.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with renamed columns.
    """
    df = df.rename(columns=COLUMN_MAP)
    return df


def detect_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect gaps in the date sequence. The dataset reports on business-day-like
    cadence with weekends/holidays skipped, so we look for gaps > 3 days.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with datetime Date column.
        
    Returns
    -------
    pd.DataFrame
        Dataframe listing date gaps with start, end, and gap duration.
    """
    date_diffs = df['Date'].diff()
    
    # Threshold: gaps larger than 4 days are notable
    large_gaps = df[date_diffs > pd.Timedelta(days=4)].copy()
    
    if len(large_gaps) == 0:
        return pd.DataFrame(columns=['gap_start', 'gap_end', 'gap_days'])
    
    gap_records = []
    for idx in large_gaps.index:
        prev_date = df.loc[idx - 1, 'Date']
        curr_date = df.loc[idx, 'Date']
        gap_days = (curr_date - prev_date).days
        gap_records.append({
            'gap_start': prev_date,
            'gap_end': curr_date,
            'gap_days': gap_days
        })
    
    return pd.DataFrame(gap_records)


def handle_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Identify and remove duplicate date entries. Keeps the last occurrence.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
        
    Returns
    -------
    Tuple[pd.DataFrame, int]
        Cleaned dataframe and count of removed duplicates.
    """
    n_duplicates = df.duplicated(subset=['Date'], keep='last').sum()
    df = df.drop_duplicates(subset=['Date'], keep='last').reset_index(drop=True)
    return df, n_duplicates


def validate_constraints(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Validate logical constraints in the data:
    1. Transfers out of CBP ≤ Children in CBP custody
    2. Discharges from HHS ≤ Children in HHS Care
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with renamed columns.
        
    Returns
    -------
    Dict[str, pd.DataFrame]
        Dictionary with anomaly dataframes for each constraint.
    """
    anomalies = {}
    
    # Constraint 1: Transfers should not exceed CBP custody
    transfer_violations = df[df['cbp_transferred'] > df['cbp_custody']].copy()
    if len(transfer_violations) > 0:
        transfer_violations = transfer_violations[['Date', 'cbp_custody', 'cbp_transferred']].copy()
        transfer_violations['excess'] = (
            transfer_violations['cbp_transferred'] - transfer_violations['cbp_custody']
        )
    anomalies['transfer_exceeds_custody'] = transfer_violations
    
    # Constraint 2: Discharges should not exceed HHS care
    discharge_violations = df[df['hhs_discharged'] > df['hhs_care']].copy()
    if len(discharge_violations) > 0:
        discharge_violations = discharge_violations[['Date', 'hhs_care', 'hhs_discharged']].copy()
        discharge_violations['excess'] = (
            discharge_violations['hhs_discharged'] - discharge_violations['hhs_care']
        )
    anomalies['discharge_exceeds_care'] = discharge_violations
    
    return anomalies


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle any remaining NaN values by enforcing a complete daily index, 
    then using forward-fill and backward-fill for continuity in time-series data.
     Keeps transparency logs for missing dates.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe potentially containing NaN values or missing dates.
        
    Returns
    -------
    pd.DataFrame
        Dataframe with complete daily index and NaN values filled.
    """
    # Enforce complete daily index
    df = df.set_index('Date').asfreq('D')
    
    numeric_cols = df.columns
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    
    # Final safety: fill any remaining NaN with 0 and convert types
    df[numeric_cols] = df[numeric_cols].fillna(0).astype(int)
    
    df = df.reset_index()
    return df


def generate_data_quality_report(
    df: pd.DataFrame,
    gaps: pd.DataFrame,
    n_duplicates: int,
    anomalies: Dict[str, pd.DataFrame]
) -> str:
    """
    Generate a comprehensive data quality report as formatted text.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.
    gaps : pd.DataFrame
        Detected date gaps.
    n_duplicates : int
        Number of duplicate rows removed.
    anomalies : Dict[str, pd.DataFrame]
        Constraint validation results.
        
    Returns
    -------
    str
        Formatted data quality report string.
    """
    report_lines = [
        "=" * 70,
        "DATA QUALITY REPORT",
        "=" * 70,
        f"\nDataset Shape: {df.shape[0]} rows x {df.shape[1]} columns",
        f"Date Range: {df['Date'].min().strftime('%Y-%m-%d')} to "
        f"{df['Date'].max().strftime('%Y-%m-%d')}",
        f"Total Duration: {(df['Date'].max() - df['Date'].min()).days} days",
        f"\nDuplicate Rows Removed: {n_duplicates}",
        f"Missing Values After Cleaning: {df.isnull().sum().sum()}",
    ]
    
    # Date gaps
    report_lines.append(f"\nDate Gaps (>4 days): {len(gaps)}")
    if len(gaps) > 0:
        for _, row in gaps.head(10).iterrows():
            report_lines.append(
                f"  {row['gap_start'].strftime('%Y-%m-%d')} -> "
                f"{row['gap_end'].strftime('%Y-%m-%d')} "
                f"({row['gap_days']} days)"
            )
        if len(gaps) > 10:
            report_lines.append(f"  ... and {len(gaps) - 10} more")
    
    # Constraint violations
    for key, anomaly_df in anomalies.items():
        label = key.replace('_', ' ').title()
        report_lines.append(f"\nConstraint Violation - {label}: {len(anomaly_df)} cases")
        if len(anomaly_df) > 0:
            for _, row in anomaly_df.head(5).iterrows():
                report_lines.append(f"  Date: {row['Date'].strftime('%Y-%m-%d')}")
    
    # Summary statistics
    report_lines.append("\n" + "=" * 70)
    report_lines.append("SUMMARY STATISTICS")
    report_lines.append("=" * 70)
    
    numeric_cols = [col for col in df.columns if col != 'Date']
    for col in numeric_cols:
        report_lines.append(
            f"\n  {DISPLAY_NAMES.get(col, col)}:"
            f"\n    Mean: {df[col].mean():,.1f}  |  Median: {df[col].median():,.0f}"
            f"\n    Min: {df[col].min():,}  |  Max: {df[col].max():,}"
            f"\n    Std Dev: {df[col].std():,.1f}"
        )
    
    report_lines.append("\n" + "=" * 70)
    
    return '\n'.join(report_lines)


def load_and_process(filepath: str = None) -> Tuple[pd.DataFrame, str]:
    """
    Full pipeline: load, clean, validate, and return processed data.
    
    This is the main entry point for the data processing module.
    
    Parameters
    ----------
    filepath : str, optional
        Path to CSV file. If None, uses default project path.
        
    Returns
    -------
    Tuple[pd.DataFrame, str]
        Cleaned dataframe and data quality report string.
    """
    if filepath is None:
        # Default path relative to project root
        filepath = str(
            Path(__file__).parent.parent / 
            'HHS_Unaccompanied_Alien_Children_Program.csv'
        )
    
    print("Loading raw data...")
    df = load_raw_data(filepath)
    print(f"  Raw rows loaded: {len(df)}")
    
    print("Cleaning numeric columns...")
    df = clean_numeric_columns(df)
    
    print("Parsing dates...")
    df = parse_dates(df)
    
    print("Renaming columns...")
    df = rename_columns(df)
    
    print("Detecting missing dates...")
    gaps = detect_missing_dates(df)
    
    print("Handling duplicates...")
    df, n_dupes = handle_duplicates(df)
    
    print("Validating constraints...")
    anomalies = validate_constraints(df)
    
    print("Filling missing values...")
    df = fill_missing_values(df)
    
    # Generate report
    report = generate_data_quality_report(df, gaps, n_dupes, anomalies)
    
    print("Data processing complete!")
    print(f"  Final dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    
    return df, report


if __name__ == '__main__':
    df, report = load_and_process()
    print(report)
    print("\nSample data (first 5 rows):")
    print(df.head().to_string())
    print("\nSample data (last 5 rows):")
    print(df.tail().to_string())
