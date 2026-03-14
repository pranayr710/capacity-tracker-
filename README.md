# UAC System Capacity & Care Load Analytics

Data analytics and forecasting dashboard for tracking system capacity and care load in the UAC program.

A comprehensive data analytics framework developed to monitor the Unaccompanied Alien Children (UAC) care pipeline. This system processes daily capacity data to detect systemic stress, calculate care load volatility, and provide 90-day time-series forecasts to transition from reactive management to proactive healthcare and shelter planning.

## Features
- **Data Ingestion & Processing:** Robust data pipeline to ingest daily operational reports from the HHS UAC Program.
- **Key Performance Indicators (KPIs):** Calculates crucial metrics such as Net Daily Intake (NDI), Care Load Growth Rate (CLGR), Care Load Volatility Index (CLVI), Backlog Accumulation Rate (BAR), and Discharge Offset Ratio (DOR).
- **Time-Series Forecasting:** Utilizes ARIMA modeling to predict future system capacity needs, offering a 90-day outlook.
- **Interactive Dashboard:** A Streamlit-based web application providing dynamic visualizations of historical data and future forecasts for intuitive analysis.
- **Automated Reporting:** Generates comprehensive data quality, pressure analysis, and forecast summary reports.

## Getting Started

### Prerequisites
- Python 3.8+
- Required Python packages (listed in `requirements.txt`)

### Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pranayr710/capacity-tracker-.git
   cd capacity-tracker-
   ```

2. **Set up a virtual environment (Recommended):**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate.bat  # On Windows
   source .venv/bin/activate     # On Linux/macOS
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

**Windows:**
Simply run the included batch script to initialize the environment and launch the dashboard:
```cmd
start_dashboard.bat
```

**Manual Execution (All Platforms):**
1. Run the data processing and analysis pipeline:
   ```bash
   python run_analysis.py
   ```
2. Launch the Streamlit dashboard:
   ```bash
   streamlit run dashboard/app.py
   ```

## Project Structure
- `analysis/`: Core analytics modules for EDA, metrics computation, and pressure analysis.
- `dashboard/`: Streamlit application code for the interactive UI.
- `data/`: Data loading scripts and local data persistence.
- `models/`: Time-series forecasting models (ARIMA).
- `report/`: Generated textual reports and summaries.
- `run_analysis.py`: Main execution script bridging data, analysis, and forecasting modules.
- `start_dashboard.bat`: Windows batch script for quick dashboard access.

## License
MIT License
