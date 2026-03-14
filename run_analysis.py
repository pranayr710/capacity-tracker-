"""
Main Analysis Pipeline Runner
"""
import sys
from pathlib import Path

project_root = str(Path(__file__).parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from data.data_loader import load_and_process
from analysis.metrics import compute_all_metrics, compute_monthly_aggregates, get_kpi_summary
from analysis.eda import generate_all_charts
from analysis.pressure import compute_all_pressure_metrics, generate_pressure_report
from models.forecasting import run_all_forecasts, get_forecast_summary

def main():
    print("=" * 70)
    print("SYSTEM CAPACITY & CARE LOAD ANALYTICS")
    print("=" * 70)

    csv_path = str(Path(__file__).parent / 'HHS_Unaccompanied_Alien_Children_Program.csv')
    df, quality_report = load_and_process(csv_path)
    print(quality_report)

    df = compute_all_metrics(df)
    df_monthly = compute_monthly_aggregates(df)
    kpis = get_kpi_summary(df)
    print("\nKPIs:"); [print(f"  {k}: {v}") for k, v in kpis.items()]

    output_dir = str(Path(__file__).parent / 'analysis' / 'figures')
    generate_all_charts(df, df_monthly, output_dir)

    df = compute_all_pressure_metrics(df)
    print(generate_pressure_report(df))

    print("\nForecasting...")
    results = run_all_forecasts(df, forecast_days=90)
    print(get_forecast_summary(results))

    df.to_csv(str(Path(__file__).parent / 'data' / 'processed_data.csv'), index=False)
    df_monthly.to_csv(str(Path(__file__).parent / 'data' / 'monthly_aggregates.csv'), index=False)

    report_dir = Path(__file__).parent / 'report'
    report_dir.mkdir(exist_ok=True)
    (report_dir / 'data_quality_report.txt').write_text(quality_report)
    (report_dir / 'pressure_analysis_report.txt').write_text(generate_pressure_report(df))
    (report_dir / 'forecast_summary.txt').write_text(get_forecast_summary(results))

    print("\nDone! Run: streamlit run dashboard/app.py")

if __name__ == '__main__':
    main()
