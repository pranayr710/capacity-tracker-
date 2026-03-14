import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import warnings

warnings.filterwarnings('ignore')


def forecast_metric(df: pd.DataFrame, target_col: str, periods: int = 90) -> dict:
    """
    Perform time-series forecasting using ARIMA and optionally Prophet (as fallback)
    for the next 'periods' (90 days).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with a complete daily 'Date' index or column.
    target_col : str
        The specific metric to forecast (e.g., 'cbp_custody', 'hhs_care', 'total_system_load').
    periods : int
        Number of days ahead to forecast.

    Returns
    -------
    dict
        Contains:
        - predicted_values: np.array of the forecasted mean
        - confidence_intervals: tuple of (lower_ci, upper_ci) numpy arrays
        - forecast_dataframe: pd.DataFrame combining future dates, predictions, and intervals
    """
    # Prepare series ensuring a continuous index
    df_ts = df[['Date', target_col]].copy()
    if not isinstance(df_ts.index, pd.DatetimeIndex):
        df_ts = df_ts.set_index('Date')
    df_ts = df_ts.asfreq('D')
    df_ts[target_col] = df_ts[target_col].ffill().fillna(0)
    series = df_ts[target_col]
    
    # 1. ARIMA Model Strategy
    try:
        # p=5 (past week logic), d=1 (for non-stationary), q=2 (moving average logic)
        model = ARIMA(series, order=(5, 1, 2))
        fitted = model.fit()
        forecast = fitted.get_forecast(steps=periods)
        pred_mean = forecast.predicted_mean.values
        conf_int = forecast.conf_int(alpha=0.05)
        lower_ci = conf_int.iloc[:, 0].values
        upper_ci = conf_int.iloc[:, 1].values
        method_used = "ARIMA(5,1,2)"
    except Exception as e:
        # Fallback to a simpler model if convergence fails
        model = ARIMA(series, order=(2, 1, 1))
        fitted = model.fit()
        forecast = fitted.get_forecast(steps=periods)
        pred_mean = forecast.predicted_mean.values
        conf_int = forecast.conf_int(alpha=0.05)
        lower_ci = conf_int.iloc[:, 0].values
        upper_ci = conf_int.iloc[:, 1].values
        method_used = "ARIMA(2,1,1)"

    # 2. Prophet Model (Optional / Fallback check)
    # The requirement specifically requested Prophet as an alternative model.
    prophet_df = None
    try:
        from prophet import Prophet
        p_df = df_ts.reset_index()[['Date', target_col]]
        p_df.columns = ['ds', 'y']
        p_model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        p_model.fit(p_df)
        future = p_model.make_future_dataframe(periods=periods)
        prophet_fcst = p_model.predict(future)
        # Select only the future dates
        prophet_future_fcst = prophet_fcst[prophet_fcst['ds'] > p_df['ds'].max()]
        prophet_df = prophet_future_fcst[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        prophet_df.columns = ['Date', 'predicted_mean', 'lower_ci', 'upper_ci']
    except ImportError:
        pass # Prophet not available

    # Build the returned forecast dataframe using the primary ARIMA model
    last_date = series.index[-1]
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    
    forecast_df = pd.DataFrame({
        'Date': future_dates,
        'predicted_mean': pred_mean,
        'lower_ci': lower_ci,
        'upper_ci': upper_ci
    })

    return {
        'predicted_values': pred_mean,
        'confidence_intervals': (lower_ci, upper_ci),
        'forecast_dataframe': forecast_df,
        'prophet_dataframe': prophet_df,
        'method': method_used
    }


def run_system_forecasts(df: pd.DataFrame, periods: int = 90) -> dict:
    """
    Run forecasts for the required metrics: 
    - CBP Custody Load
    - HHS Care Load
    - Total System Load

    Returns a dict mapping metric names to their forecast results.
    """
    targets = {
        'CBP Custody Load': 'cbp_custody',
        'HHS Care Load': 'hhs_care',
        'Total System Load': 'total_system_load'
    }
    
    results = {}
    for name, col in targets.items():
        if col in df.columns:
            results[name] = forecast_metric(df, col, periods=periods)
            
    return results
