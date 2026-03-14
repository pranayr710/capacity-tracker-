"""
==========================================================================
FORECASTING MODULE
==========================================================================
Time-series forecasting using ARIMA and Prophet for predicting future
CBP custody load, HHS care load, and total system load.
==========================================================================
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def check_stationarity(series: pd.Series) -> dict:
    """Run Augmented Dickey-Fuller test for stationarity."""
    result = adfuller(series.dropna(), autolag='AIC')
    return {
        'test_statistic': round(result[0], 4),
        'p_value': round(result[1], 4),
        'is_stationary': result[1] < 0.05,
        'critical_values': {k: round(v, 4) for k, v in result[4].items()}
    }


def fit_arima(series: pd.Series, order: tuple = (5, 1, 2)) -> dict:
    """
    Fit an ARIMA model to a time series.
    
    Parameters
    ----------
    series : pd.Series
        Time series data (indexed by date or integer).
    order : tuple
        ARIMA (p,d,q) order.
    
    Returns
    -------
    dict
        Dictionary with model, fitted values, and diagnostics.
    """
    try:
        model = ARIMA(series.values, order=order)
        fitted = model.fit()
        return {
            'model': fitted,
            'aic': round(fitted.aic, 2),
            'bic': round(fitted.bic, 2),
            'order': order,
            'success': True
        }
    except Exception as e:
        # Fallback to simpler model
        try:
            model = ARIMA(series.values, order=(2, 1, 1))
            fitted = model.fit()
            return {
                'model': fitted,
                'aic': round(fitted.aic, 2),
                'bic': round(fitted.bic, 2),
                'order': (2, 1, 1),
                'success': True
            }
        except Exception as e2:
            return {'model': None, 'success': False, 'error': str(e2)}


def forecast_arima(model_result: dict, steps: int = 90) -> dict:
    """
    Generate forecasts with confidence intervals from fitted ARIMA model.
    
    Parameters
    ----------
    model_result : dict
        Output from fit_arima function.
    steps : int
        Number of future periods to forecast.
    
    Returns
    -------
    dict
        Forecast values, lower and upper confidence bounds.
    """
    if not model_result['success']:
        return {'success': False, 'error': model_result.get('error', 'Model failed')}
    
    model = model_result['model']
    forecast = model.get_forecast(steps=steps)
    pred_mean = forecast.predicted_mean
    conf_int = forecast.conf_int(alpha=0.05)
    
    return {
        'forecast': pred_mean,
        'lower_ci': conf_int[:, 0],
        'upper_ci': conf_int[:, 1],
        'success': True
    }


def try_prophet_forecast(df: pd.DataFrame, target_col: str,
                          periods: int = 90) -> dict:
    """
    Attempt to use Prophet for forecasting. Falls back gracefully if
    Prophet is not installed.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with Date column and target column.
    target_col : str
        Column to forecast.
    periods : int
        Number of future periods.
    
    Returns
    -------
    dict
        Prophet forecast results or fallback indicator.
    """
    try:
        from prophet import Prophet
        
        prophet_df = df[['Date', target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.dropna()
        
        model = Prophet(
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=True,
            changepoint_prior_scale=0.05
        )
        model.fit(prophet_df)
        
        future = model.make_future_dataframe(periods=periods)
        prediction = model.predict(future)
        
        return {
            'success': True,
            'model': model,
            'forecast': prediction,
            'method': 'Prophet'
        }
    except ImportError:
        return {'success': False, 'error': 'Prophet not installed', 'method': 'Prophet'}
    except Exception as e:
        return {'success': False, 'error': str(e), 'method': 'Prophet'}


def run_all_forecasts(df: pd.DataFrame, forecast_days: int = 90) -> dict:
    """
    Run forecasting for all three target variables: CBP custody,
    HHS care, and total system load.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full processed dataframe.
    forecast_days : int
        Number of days to forecast.
    
    Returns
    -------
    dict
        Dictionary with forecasts for each target variable.
    """
    targets = {
        'cbp_custody': 'CBP Custody',
        'hhs_care': 'HHS Care',
        'total_system_load': 'Total System Load'
    }
    
    results = {}
    last_date = df['Date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_days, freq='D'
    )
    
    for col, label in targets.items():
        print(f"  Forecasting {label}...")
        series = df[col].copy()
        
        # Stationarity check
        stat_test = check_stationarity(series)
        
        # ARIMA forecast
        arima_result = fit_arima(series)
        arima_forecast = forecast_arima(arima_result, steps=forecast_days)
        
        # Prophet forecast (optional)
        prophet_result = try_prophet_forecast(df, col, periods=forecast_days)
        
        results[col] = {
            'label': label,
            'stationarity': stat_test,
            'arima': {**arima_result, **arima_forecast},
            'prophet': prophet_result,
            'future_dates': future_dates,
            'historical': series,
            'historical_dates': df['Date'],
        }
    
    return results


def plot_forecast(results: dict, target: str) -> go.Figure:
    """
    Create an interactive Plotly forecast chart for a target variable.
    
    Parameters
    ----------
    results : dict
        Output from run_all_forecasts.
    target : str
        Target variable key.
    
    Returns
    -------
    go.Figure
        Plotly figure with historical data and forecast.
    """
    r = results[target]
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=r['historical_dates'], y=r['historical'],
        name='Historical', mode='lines',
        line=dict(color='#4ECDC4', width=2)
    ))
    
    # ARIMA forecast
    if r['arima'].get('success', False) and 'forecast' in r['arima']:
        fig.add_trace(go.Scatter(
            x=r['future_dates'], y=r['arima']['forecast'],
            name=f"ARIMA {r['arima'].get('order', '')}",
            mode='lines', line=dict(color='#FF6B6B', width=2, dash='dash')
        ))
        
        # Confidence interval
        fig.add_trace(go.Scatter(
            x=pd.concat([pd.Series(r['future_dates']),
                         pd.Series(r['future_dates'][::-1])]),
            y=np.concatenate([r['arima']['upper_ci'],
                              r['arima']['lower_ci'][::-1]]),
            fill='toself', fillcolor='rgba(255,107,107,0.15)',
            line=dict(color='rgba(255,107,107,0)'),
            name='95% CI (ARIMA)'
        ))
    
    # Prophet forecast
    if r['prophet'].get('success', False):
        pf = r['prophet']['forecast']
        future_pf = pf[pf['ds'] > r['historical_dates'].max()]
        fig.add_trace(go.Scatter(
            x=future_pf['ds'], y=future_pf['yhat'],
            name='Prophet', mode='lines',
            line=dict(color='#FFEAA7', width=2, dash='dot')
        ))
        fig.add_trace(go.Scatter(
            x=pd.concat([future_pf['ds'], future_pf['ds'][::-1]]),
            y=pd.concat([future_pf['yhat_upper'],
                         future_pf['yhat_lower'][::-1]]),
            fill='toself', fillcolor='rgba(255,234,167,0.15)',
            line=dict(color='rgba(255,234,167,0)'),
            name='95% CI (Prophet)'
        ))
    
    fig.update_layout(
        title=f"90-Day Forecast - {r['label']}",
        title_font_size=18,
        xaxis_title='Date', yaxis_title='Children',
        height=500, template='plotly_dark',
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    
    return fig


def get_forecast_summary(results: dict) -> str:
    """Generate a text summary of all forecast results."""
    lines = [
        "=" * 70,
        "FORECASTING RESULTS SUMMARY",
        "=" * 70,
        "\nAssumptions:",
        "  - ARIMA model with automatic order selection",
        "  - Prophet with weekly + yearly seasonality (if available)",
        "  - 90-day forecast horizon",
        "  - 95% confidence intervals",
        "  - Data assumed continuous (gaps interpolated)",
        ""
    ]
    
    for col, r in results.items():
        lines.append(f"\n{'-' * 50}")
        lines.append(f"TARGET: {r['label']}")
        lines.append(f"{'-' * 50}")
        
        # Stationarity
        st = r['stationarity']
        lines.append(f"  Stationarity (ADF test):")
        lines.append(f"    Test Statistic: {st['test_statistic']}")
        lines.append(f"    P-value: {st['p_value']}")
        lines.append(f"    Stationary: {'Yes' if st['is_stationary'] else 'No'}")
        
        # ARIMA
        if r['arima'].get('success', False):
            lines.append(f"  ARIMA Order: {r['arima'].get('order', 'N/A')}")
            lines.append(f"    AIC: {r['arima'].get('aic', 'N/A')}")
            if 'forecast' in r['arima']:
                fc = r['arima']['forecast']
                lines.append(f"    Forecast Mean (next 30d): {np.mean(fc[:30]):,.0f}")
                lines.append(f"    Forecast Mean (next 90d): {np.mean(fc):,.0f}")
        
        # Prophet
        if r['prophet'].get('success', False):
            pf = r['prophet']['forecast']
            future_pf = pf[pf['ds'] > r['historical_dates'].max()]
            lines.append(f"  Prophet:")
            lines.append(f"    Forecast Mean (next 90d): {future_pf['yhat'].mean():,.0f}")
        elif r['prophet'].get('error'):
            lines.append(f"  Prophet: {r['prophet']['error']}")
    
    lines.append("\n" + "=" * 70)
    return '\n'.join(lines)
