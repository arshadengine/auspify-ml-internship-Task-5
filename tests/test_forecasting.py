"""Unit and Streamlit UI tests for Task 5: Netflix Trend Forecasting Model."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

TASK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK_DIR))

from src.data_prep import (
    ID_COLUMNS,
    TARGET_SERIES,
    TIME_FEATURE_COLUMNS,
    analyze_historical_trends,
    build_feature_row,
    build_monthly_series,
    build_supervised_frame,
    compute_additive_decomposition,
    load_raw_dataset,
    prepare_temporal_records,
)
from src.forecasting import (
    ARTIFACT_FILENAME,
    REPORT_FILENAME,
    TrendForecaster,
    fit_forecaster,
    run_pipeline,
    train_forecaster_for_app,
)


def test_temporal_prep_and_leak_free_feature_engineering() -> None:
    raw = load_raw_dataset()
    prep = prepare_temporal_records(raw)

    for col in ID_COLUMNS:
        assert col not in prep.columns
    assert {"added_year", "added_month", "added_quarter", "catalog_lag_years"}.issubset(
        prep.columns
    )

    series = build_monthly_series(prep, target="All Content")
    assert len(series) == 81
    assert int((series == 0).sum()) == 0
    assert series.index[0] == pd.Timestamp("2015-01-01")
    assert series.index[-1] == pd.Timestamp("2021-09-01")

    # Verify lag_1 and lag_12 match exact historical values with zero future leakage
    vals = series.to_numpy(dtype=float)
    target_idx = 20
    dt = pd.Timestamp(series.index[target_idx])
    feat_row = build_feature_row(vals[:target_idx], dt, pd.Timestamp(series.index[0]))
    assert set(feat_row.keys()) == set(TIME_FEATURE_COLUMNS)
    assert feat_row["lag_1"] == vals[target_idx - 1]
    assert feat_row["lag_2"] == vals[target_idx - 2]
    assert feat_row["lag_12"] == vals[target_idx - 12]
    assert feat_row["time_idx"] == float(target_idx)

    X, y, dates = build_supervised_frame(series, min_history=12)
    assert list(X.columns) == TIME_FEATURE_COLUMNS
    assert len(X) == len(series) - 12
    assert len(y) == len(series) - 12
    assert dates[0] == pd.Timestamp("2016-01-01")
    assert np.allclose(X["lag_1"].to_numpy(), vals[11:-1])
    assert np.allclose(y, vals[12:])


def test_decomposition_and_historical_trends() -> None:
    raw = load_raw_dataset()
    series = build_monthly_series(raw, target="Movie")
    decomp = compute_additive_decomposition(series)
    assert {"observed", "trend", "seasonal", "residual"}.issubset(decomp.columns)
    assert len(decomp) == len(series)
    assert abs(float(decomp["seasonal"].mean())) < 1.0

    trends = analyze_historical_trends(raw)
    summary = trends["dataset_summary"]
    assert summary["total_rows"] == len(raw)
    assert summary["modeling_months"] == 81
    assert summary["excluded_id_columns"] == ["show_id"]
    assert len(trends["seasonality_profile"]) == 12
    assert len(trends["annual_trends"]) >= 10
    assert len(trends["genre_trends"]) > 0
    assert len(trends["freshness_trends"]) > 0


def test_pipeline_evaluation_persistence_and_future_forecast(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    reports_dir = tmp_path / "reports"

    report = run_pipeline(
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        test_horizon=12,
        forecast_horizon=12,
    )

    assert (artifacts_dir / ARTIFACT_FILENAME).exists()
    assert (reports_dir / REPORT_FILENAME).exists()
    assert (reports_dir / "historical_trends.png").exists()
    assert (reports_dir / "model_comparison.png").exists()
    assert (reports_dir / "forecast_horizon.png").exists()
    assert (reports_dir / "seasonality_decomposition.png").exists()

    parsed = json.loads((reports_dir / REPORT_FILENAME).read_text(encoding="utf-8"))
    assert set(parsed["best_model_by_target"].keys()) == set(TARGET_SERIES)
    for target in TARGET_SERIES:
        lb = parsed["leaderboard_by_target"][target]
        assert len(lb) == 5
        rmses = [r["rmse"] for r in lb]
        assert rmses == sorted(rmses)
        # Best model should outperform Seasonal Naive baseline
        assert lb[0]["mase"] < 1.0

    forecaster = TrendForecaster.load(artifacts_dir)
    fc = forecaster.forecast(target="All Content", horizon=15)
    assert len(fc) == 15
    assert fc["date"].iloc[0] == pd.Timestamp("2021-10-01")
    assert (fc["predicted_titles"] >= 0).all()
    assert (fc["lower_95"] <= fc["lower_80"]).all()
    assert (fc["lower_80"] <= fc["predicted_titles"]).all()
    assert (fc["predicted_titles"] <= fc["upper_80"]).all()
    assert (fc["upper_80"] <= fc["upper_95"]).all()

    combined = forecaster.forecast_combined_breakdown(horizon=6)
    assert len(combined) == 6
    assert {"movie_forecast", "tv_show_forecast", "projected_tv_share_pct"}.issubset(
        combined.columns
    )

    imp = forecaster.get_feature_importance("All Content")
    assert len(imp) == len(TIME_FEATURE_COLUMNS)
    assert imp["mean_importance"].sum() == pytest.approx(1.0, abs=0.05)

    with pytest.raises(ValueError, match="horizon"):
        forecaster.forecast(target="All Content", horizon=0)

    app_fc = train_forecaster_for_app()
    assert set(app_fc.best_model_by_target.keys()) == set(TARGET_SERIES)


def test_streamlit_app_renders_and_interacts() -> None:
    app_path = TASK_DIR / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    # Toggle Dark Mode
    at.button(key="theme_toggle_btn").click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"

    # Change target to TV Show and horizon to 18 months
    at.selectbox(key="sidebar_target").select("TV Show").run()
    at.slider(key="sidebar_horizon").set_value(18).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 18
