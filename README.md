# Task 5 (Advanced) — Netflix Trend Forecasting Model

Forecast future Netflix content release trends from historical catalog additions using a modular time-series machine learning pipeline (**time-based feature engineering**, **historical trend analysis**, **multi-model benchmarking**, **chronological backtesting**, and **multi-horizon future predictions**) paired with an interactive **Streamlit** web application.

## Task Workflow

1. **Time-Based Feature Engineering (`src/data_prep.py`)**: Parses `date_added`, excludes identifier `show_id`, aggregates continuous monthly series (`2015-01` to `2021-09`, 81 zero-gap months) across `All Content`, `Movie`, and `TV Show`, and constructs 21 leak-free temporal features (`time_idx`, `time_idx_log`, Fourier `sin`/`cos` month & quarter cycles, `lag_1..lag_12`, rolling mean/std windows, EWMA momentum, and YoY differences).
2. **Historical Trend Analysis (`src/data_prep.py`)**: Analyzes annual catalog expansion (`2008–2021`), rising TV Show share, calendar-month seasonality (mid-year & Q4 peaks), top genre trajectories, and catalog freshness (`added_year - release_year`).
3. **Forecasting Models (`src/forecasting.py`)**: Benchmarks **Holt-Winters Exponential Smoothing (Damped Trend)**, **Random Forest Regressor**, **Ridge Regression**, **Gradient Boosting Regressor**, and **Seasonal Naive** baseline.
4. **Evaluation Metrics & Backtesting (`src/forecasting.py`)**: Evaluates strict 12-month chronological recursive holdout (`2020-10` to `2021-09`) plus 3-fold expanding-window walk-forward CV using **MAE**, **RMSE**, **MAPE**, **sMAPE**, **R²**, and **MASE**.
5. **Future Predictions & Streamlit App (`app.py`)**: Refits on 100% of historical observations to project 3–24 months ahead with 80% and 95% confidence bands, Movie vs TV Show split forecasts, interactive Light/Dark theme toggle, additive decomposition, and CSV/JSON downloads.

## Folder Structure

```text
Task_5_Trend_Forecasting/
├── .streamlit/
│   └── config.toml                    # Light-mode default theme config
├── artifacts/
│   └── trend_forecaster_artifacts.joblib
├── reports/
│   ├── evaluation_report.json         # Holdout & CV metrics, backtests, trends, forecasts
│   ├── historical_trends.png          # Annual Movie/TV growth & monthly seasonality
│   ├── model_comparison.png           # 5-model RMSE/MAE benchmark & 12M backtest
│   ├── forecast_horizon.png           # Future forecast with 80%/95% bands & format split
│   └── seasonality_decomposition.png  # Observed/trend/seasonal/residual + feature importance
├── src/
│   ├── __init__.py
│   ├── data_prep.py                   # Temporal parsing, lags/Fourier features, trend analysis
│   └── forecasting.py                 # 5 forecasting models, CV, predictions & plots
├── tests/
│   └── test_forecasting.py            # Unit tests + Streamlit AppTest verification
├── app.py                             # Dedicated Streamlit UI (Light/Dark theme toggle)
├── Dataset.csv
├── run_pipeline.py                    # CLI forecasting & evaluation entrypoint
└── requirements.txt
```

## Quickstart

From the workspace root:

```powershell
# 1. Run forecasting pipeline and generate artifacts & evaluation reports
.venv\Scripts\python.exe Task_5_Trend_Forecasting\run_pipeline.py

# 2. Run unit & UI tests
.venv\Scripts\python.exe -m pytest Task_5_Trend_Forecasting\tests -v

# 3. Launch the Streamlit app
.venv\Scripts\streamlit.exe run Task_5_Trend_Forecasting\app.py
```
