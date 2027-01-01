"""Time-series forecasting models, evaluation, future predictions, and persistence for Task 5."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_prep import (
    DEFAULT_MODELING_END,
    DEFAULT_MODELING_START,
    FEATURE_DISPLAY_NAMES,
    TARGET_SERIES,
    TASK_DIR,
    TIME_FEATURE_COLUMNS,
    analyze_historical_trends,
    build_feature_row,
    build_monthly_series,
    build_supervised_frame,
    compute_additive_decomposition,
    load_raw_dataset,
)

ARTIFACTS_DIR = TASK_DIR / "artifacts"
REPORTS_DIR = TASK_DIR / "reports"
ARTIFACT_FILENAME = "trend_forecaster_artifacts.joblib"
REPORT_FILENAME = "evaluation_report.json"

DEFAULT_TEST_HORIZON = 12
DEFAULT_FORECAST_HORIZON = 12

MODEL_COLORS: dict[str, str] = {
    "Holt-Winters (Damped)": "#E50914",
    "Random Forest": "#2563EB",
    "Ridge Regression": "#10B981",
    "Gradient Boosting": "#F59E0B",
    "Seasonal Naive": "#6B7280",
}

TARGET_COLORS: dict[str, str] = {
    "All Content": "#E50914",
    "Movie": "#2563EB",
    "TV Show": "#10B981",
}


class BaseTimeForecaster:
    """Common interface for monthly time-series forecasting models."""

    name: str = "Base"

    def fit(self, series: pd.Series) -> "BaseTimeForecaster":
        raise NotImplementedError

    def predict_horizon(self, horizon: int) -> np.ndarray:
        raise NotImplementedError


class SeasonalNaiveForecaster(BaseTimeForecaster):
    """Benchmark forecaster repeating observations from the same month 12 steps prior."""

    name = "Seasonal Naive"

    def __init__(self, season_length: int = 12) -> None:
        self.season_length = season_length
        self.history_: np.ndarray = np.array([], dtype=float)

    def fit(self, series: pd.Series) -> "SeasonalNaiveForecaster":
        if len(series) < self.season_length:
            raise ValueError(
                f"SeasonalNaive requires >= {self.season_length} observations."
            )
        self.history_ = series.to_numpy(dtype=float).copy()
        return self

    def predict_horizon(self, horizon: int) -> np.ndarray:
        buf = list(self.history_)
        preds: list[float] = []
        for _ in range(horizon):
            val = max(0.0, float(buf[-self.season_length]))
            preds.append(val)
            buf.append(val)
        return np.asarray(preds, dtype=float)


class HoltWintersDampedForecaster(BaseTimeForecaster):
    """
    Additive Holt-Winters Exponential Smoothing with Damped Trend.

    Optimizes level (alpha), trend (beta), seasonal (gamma), and damping (phi)
    parameters via L-BFGS-B minimizing one-step-ahead training MSE.
    """

    name = "Holt-Winters (Damped)"

    def __init__(self, season_length: int = 12) -> None:
        self.season_length = season_length
        self.history_: np.ndarray = np.array([], dtype=float)
        self.params_: tuple[float, float, float, float] = (0.25, 0.05, 0.20, 0.90)
        self.state_: tuple[float, float, list[float]] | None = None

    def _simulate(
        self,
        y: np.ndarray,
        params: tuple[float, float, float, float],
    ) -> tuple[float, tuple[float, float, list[float]]]:
        alpha, beta, gamma, phi = params
        m = self.season_length
        if len(y) >= 2 * m:
            level = float(np.mean(y[:m]))
            trend = float((np.mean(y[m : 2 * m]) - np.mean(y[:m])) / m)
            seasonals = [float(y[i] - level) for i in range(m)]
        else:
            level = float(np.mean(y[:m]))
            trend = 0.0
            seasonals = [float(y[i] - level) for i in range(m)]

        sq_errors: list[float] = []
        for t in range(len(y)):
            seas = seasonals[t % m]
            yhat = level + phi * trend + seas
            err = float(y[t] - yhat)
            sq_errors.append(err * err)

            level_new = alpha * (float(y[t]) - seas) + (1.0 - alpha) * (level + phi * trend)
            trend_new = beta * (level_new - level) + (1.0 - beta) * phi * trend
            seasonals[t % m] = gamma * (float(y[t]) - level_new) + (1.0 - gamma) * seas
            level, trend = level_new, trend_new

        mse = float(np.mean(sq_errors)) if sq_errors else 0.0
        return mse, (level, trend, seasonals)

    def fit(self, series: pd.Series) -> "HoltWintersDampedForecaster":
        y = series.to_numpy(dtype=float)
        if len(y) < self.season_length + 2:
            raise ValueError(
                f"Holt-Winters requires at least {self.season_length + 2} observations."
            )
        self.history_ = y.copy()

        res = minimize(
            lambda p: self._simulate(y, (float(p[0]), float(p[1]), float(p[2]), float(p[3])))[0],
            x0=np.array([0.25, 0.05, 0.20, 0.90]),
            bounds=[(0.01, 0.90), (0.0, 0.50), (0.01, 0.90), (0.60, 0.99)],
            method="L-BFGS-B",
        )
        best_params = (
            float(res.x[0]),
            float(res.x[1]),
            float(res.x[2]),
            float(res.x[3]),
        )
        self.params_ = best_params
        _, self.state_ = self._simulate(y, best_params)
        return self

    def predict_horizon(self, horizon: int) -> np.ndarray:
        if self.state_ is None:
            raise RuntimeError("Model must be fitted before calling predict_horizon.")
        level, trend, seasonals = self.state_
        _, _, _, phi = self.params_
        m = self.season_length
        n = len(self.history_)
        preds: list[float] = []
        phi_accum = 0.0
        for step in range(1, horizon + 1):
            phi_accum += phi**step
            seas = seasonals[(n + step - 1) % m]
            val = max(0.0, level + phi_accum * trend + seas)
            preds.append(float(val))
        return np.asarray(preds, dtype=float)


class RecursiveFeatureForecaster(BaseTimeForecaster):
    """Recursive multi-step ML forecaster trained on engineered time-based features."""

    def __init__(self, name: str, estimator: Any, min_history: int = 12) -> None:
        self.name = name
        self.estimator = estimator
        self.min_history = min_history
        self.history_: np.ndarray = np.array([], dtype=float)
        self.start_dt_: pd.Timestamp | None = None
        self.last_dt_: pd.Timestamp | None = None

    def fit(self, series: pd.Series) -> "RecursiveFeatureForecaster":
        X, y, _ = build_supervised_frame(series, min_history=self.min_history)
        self.estimator.fit(X, y)
        self.history_ = series.to_numpy(dtype=float).copy()
        self.start_dt_ = pd.Timestamp(series.index[0])
        self.last_dt_ = pd.Timestamp(series.index[-1])
        return self

    def predict_horizon(self, horizon: int) -> np.ndarray:
        if self.start_dt_ is None or self.last_dt_ is None:
            raise RuntimeError("Model must be fitted before calling predict_horizon.")

        buf = list(self.history_)
        preds: list[float] = []
        cur_dt = self.last_dt_
        for _ in range(horizon):
            cur_dt = cur_dt + pd.DateOffset(months=1)
            row = build_feature_row(np.asarray(buf, dtype=float), cur_dt, self.start_dt_)
            X_step = pd.DataFrame([row], columns=TIME_FEATURE_COLUMNS)
            yhat = max(0.0, float(self.estimator.predict(X_step)[0]))
            preds.append(yhat)
            buf.append(yhat)
        return np.asarray(preds, dtype=float)


def _make_model_factories(random_state: int = 42) -> list[tuple[str, Any]]:
    return [
        ("Holt-Winters (Damped)", lambda: HoltWintersDampedForecaster(season_length=12)),
        (
            "Random Forest",
            lambda: RecursiveFeatureForecaster(
                name="Random Forest",
                estimator=RandomForestRegressor(
                    n_estimators=220,
                    max_depth=5,
                    min_samples_leaf=2,
                    random_state=random_state,
                ),
            ),
        ),
        (
            "Ridge Regression",
            lambda: RecursiveFeatureForecaster(
                name="Ridge Regression",
                estimator=Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("ridge", Ridge(alpha=25.0)),
                    ]
                ),
            ),
        ),
        (
            "Gradient Boosting",
            lambda: RecursiveFeatureForecaster(
                name="Gradient Boosting",
                estimator=GradientBoostingRegressor(
                    n_estimators=120,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    random_state=random_state,
                ),
            ),
        ),
        ("Seasonal Naive", lambda: SeasonalNaiveForecaster(season_length=12)),
    ]


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_series: np.ndarray,
    season_length: int = 12,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, sMAPE, R2, and MASE for a forecast horizon."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))

    denom = np.maximum(np.abs(yt), 1.0)
    mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)

    smape_denom = np.maximum(np.abs(yt) + np.abs(yp), 1e-6)
    smape = float(np.mean(2.0 * np.abs(yp - yt) / smape_denom) * 100.0)

    r2 = float(r2_score(yt, yp)) if len(yt) > 1 and np.var(yt) > 0 else 0.0

    if len(train_series) > season_length:
        naive_diffs = np.abs(train_series[season_length:] - train_series[:-season_length])
        scale = float(np.mean(naive_diffs))
    else:
        scale = float(np.mean(np.abs(np.diff(train_series)))) if len(train_series) > 1 else 1.0
    mase = float(mae / max(scale, 1e-6))

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2),
        "smape_pct": round(smape, 2),
        "r2": round(r2, 4),
        "mase": round(mase, 4),
    }


def _walk_forward_cv_metrics(
    series: pd.Series,
    model_factory: Any,
    n_splits: int = 3,
    fold_horizon: int = 6,
) -> tuple[float, float]:
    """Run expanding-window walk-forward CV over recent historical segments."""
    n = len(series)
    if n < 36 + fold_horizon:
        return 0.0, 0.0

    maes: list[float] = []
    rmses: list[float] = []
    for k in range(n_splits, 0, -1):
        val_end = n - (k - 1) * fold_horizon
        val_start = val_end - fold_horizon
        if val_start < 30:
            continue
        tr = series.iloc[:val_start]
        va = series.iloc[val_start:val_end]
        model = model_factory()
        model.fit(tr)
        preds = model.predict_horizon(len(va))
        maes.append(float(mean_absolute_error(va.to_numpy(dtype=float), preds)))
        rmses.append(float(root_mean_squared_error(va.to_numpy(dtype=float), preds)))

    if not maes:
        return 0.0, 0.0
    return round(float(np.mean(maes)), 2), round(float(np.mean(rmses)), 2)


def evaluate_models_chronological(
    series: pd.Series,
    test_horizon: int = DEFAULT_TEST_HORIZON,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """
    Evaluate all 5 forecasting models on a strict chronological holdout split.

    Training uses `series[:-test_horizon]` and evaluation runs recursive
    multi-step forecasting over `series[-test_horizon:]` with zero leakage.
    """
    if len(series) <= test_horizon + 24:
        raise ValueError(
            f"Series length ({len(series)}) is too short for test_horizon={test_horizon}."
        )

    train_s = series.iloc[:-test_horizon]
    test_s = series.iloc[-test_horizon:]
    y_test = test_s.to_numpy(dtype=float)
    y_train = train_s.to_numpy(dtype=float)

    results: list[dict[str, Any]] = []
    backtest_preds: dict[str, list[float]] = {}

    for model_name, factory in _make_model_factories(random_state=random_state):
        t0 = time.perf_counter()
        model = factory()
        model.fit(train_s)
        preds = model.predict_horizon(test_horizon)
        elapsed = time.perf_counter() - t0

        metrics = compute_forecast_metrics(y_test, preds, y_train)
        cv_mae, cv_rmse = _walk_forward_cv_metrics(train_s, factory, n_splits=3, fold_horizon=6)

        results.append(
            {
                "model_name": model_name,
                **metrics,
                "cv_mae": cv_mae,
                "cv_rmse": cv_rmse,
                "residual_std": round(float(np.std(y_test - preds)), 2),
                "fit_seconds": round(float(elapsed), 3),
            }
        )
        backtest_preds[model_name] = [round(float(v), 2) for v in preds]

    results.sort(key=lambda r: (r["rmse"], r["mae"]))
    return results, backtest_preds


@dataclass
class TrendForecaster:
    """Persisted multi-target Netflix Trend Forecasting engine."""

    series_map: dict[str, pd.Series]
    fitted_models: dict[str, dict[str, BaseTimeForecaster]]
    best_model_by_target: dict[str, str]
    leaderboard_by_target: dict[str, list[dict[str, Any]]]
    backtest_by_target: dict[str, dict[str, Any]]
    historical_trends: dict[str, Any]
    test_horizon: int = DEFAULT_TEST_HORIZON

    def _residual_scale(self, target: str, model_name: str) -> float:
        rows = self.leaderboard_by_target[target]
        match = next((r for r in rows if r["model_name"] == model_name), rows[0])
        return max(float(match.get("rmse", 10.0)), 4.0)

    def forecast(
        self,
        target: str = "All Content",
        horizon: int = DEFAULT_FORECAST_HORIZON,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """
        Generate future monthly predictions with 80% and 95% confidence bands.
        """
        if target not in self.series_map:
            raise ValueError(f"Unknown target '{target}'. Expected one of {list(self.series_map.keys())}.")
        if horizon < 1 or horizon > 36:
            raise ValueError("Forecast horizon must be between 1 and 36 months.")

        chosen_model = model_name or self.best_model_by_target[target]
        target_models = self.fitted_models[target]
        if chosen_model not in target_models:
            raise ValueError(f"Unknown model '{chosen_model}'. Available: {list(target_models.keys())}.")

        model = target_models[chosen_model]
        raw_preds = model.predict_horizon(horizon)
        sigma = self._residual_scale(target, chosen_model)

        last_dt = pd.Timestamp(self.series_map[target].index[-1])
        future_dates = pd.date_range(
            start=last_dt + pd.DateOffset(months=1),
            periods=horizon,
            freq="MS",
        )

        rows: list[dict[str, Any]] = []
        for idx, (dt, pred) in enumerate(zip(future_dates, raw_preds), start=1):
            # Uncertainty expands gently with forecast horizon
            step_sigma = sigma * float(np.sqrt(1.0 + 0.08 * (idx - 1)))
            p_val = max(0.0, float(pred))
            rows.append(
                {
                    "date": dt,
                    "year_month": dt.strftime("%Y-%m"),
                    "horizon_step": idx,
                    "target": target,
                    "model_name": chosen_model,
                    "predicted_titles": round(p_val, 1),
                    "lower_80": round(max(0.0, p_val - 1.2816 * step_sigma), 1),
                    "upper_80": round(p_val + 1.2816 * step_sigma, 1),
                    "lower_95": round(max(0.0, p_val - 1.9600 * step_sigma), 1),
                    "upper_95": round(p_val + 1.9600 * step_sigma, 1),
                }
            )
        return pd.DataFrame(rows)

    def forecast_combined_breakdown(
        self,
        horizon: int = DEFAULT_FORECAST_HORIZON,
    ) -> pd.DataFrame:
        """Forecast All Content, Movie, and TV Show side-by-side for future months."""
        all_df = self.forecast("All Content", horizon=horizon)
        mov_df = self.forecast("Movie", horizon=horizon)
        tv_df = self.forecast("TV Show", horizon=horizon)

        combined = pd.DataFrame(
            {
                "date": all_df["date"],
                "year_month": all_df["year_month"],
                "horizon_step": all_df["horizon_step"],
                "all_content_forecast": all_df["predicted_titles"],
                "movie_forecast": mov_df["predicted_titles"],
                "tv_show_forecast": tv_df["predicted_titles"],
                "lower_80": all_df["lower_80"],
                "upper_80": all_df["upper_80"],
                "lower_95": all_df["lower_95"],
                "upper_95": all_df["upper_95"],
            }
        )
        denom = np.maximum(
            combined["movie_forecast"] + combined["tv_show_forecast"], 1.0
        )
        combined["projected_tv_share_pct"] = np.round(
            (combined["tv_show_forecast"] / denom) * 100.0, 1
        )
        return combined

    def get_feature_importance(self, target: str = "All Content") -> pd.DataFrame:
        """Return engineered time-feature importances from Random Forest & Gradient Boosting."""
        rf_model = self.fitted_models[target]["Random Forest"]
        gbr_model = self.fitted_models[target]["Gradient Boosting"]

        rf_imp = np.asarray(rf_model.estimator.feature_importances_, dtype=float)
        gbr_imp = np.asarray(gbr_model.estimator.feature_importances_, dtype=float)
        avg_imp = 0.5 * (rf_imp + gbr_imp)

        df_imp = pd.DataFrame(
            {
                "feature": TIME_FEATURE_COLUMNS,
                "display_name": [FEATURE_DISPLAY_NAMES[f] for f in TIME_FEATURE_COLUMNS],
                "rf_importance": np.round(rf_imp, 4),
                "gbr_importance": np.round(gbr_imp, 4),
                "mean_importance": np.round(avg_imp, 4),
            }
        ).sort_values("mean_importance", ascending=False)
        return df_imp.reset_index(drop=True)

    def save(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> Path:
        out_dir = Path(artifacts_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / ARTIFACT_FILENAME
        joblib.dump(self, path)
        return path

    @classmethod
    def load(cls, artifacts_dir: Path | str = ARTIFACTS_DIR) -> "TrendForecaster":
        path = Path(artifacts_dir) / ARTIFACT_FILENAME
        if not path.exists():
            raise FileNotFoundError(f"Forecasting artifacts not found at {path}")
        return joblib.load(path)


def fit_forecaster(
    df: pd.DataFrame,
    start_date: str = DEFAULT_MODELING_START,
    end_date: str = DEFAULT_MODELING_END,
    test_horizon: int = DEFAULT_TEST_HORIZON,
    random_state: int = 42,
) -> TrendForecaster:
    """Fit and benchmark all time-series forecasting models across all 3 content targets."""
    trends = analyze_historical_trends(df)
    series_map: dict[str, pd.Series] = {}
    fitted_models: dict[str, dict[str, BaseTimeForecaster]] = {}
    best_model_by_target: dict[str, str] = {}
    leaderboard_by_target: dict[str, list[dict[str, Any]]] = {}
    backtest_by_target: dict[str, dict[str, Any]] = {}

    for target in TARGET_SERIES:
        series = build_monthly_series(
            df,
            target=target,
            start_date=start_date,
            end_date=end_date,
        )
        series_map[target] = series

        leaderboard, backtest_preds = evaluate_models_chronological(
            series,
            test_horizon=test_horizon,
            random_state=random_state,
        )
        leaderboard_by_target[target] = leaderboard
        best_model_by_target[target] = leaderboard[0]["model_name"]

        test_slice = series.iloc[-test_horizon:]
        backtest_by_target[target] = {
            "dates": [d.strftime("%Y-%m") for d in test_slice.index],
            "actual": [round(float(v), 1) for v in test_slice.to_numpy()],
            "predictions": backtest_preds,
        }

        # Refit all models on 100% of historical observations for future forecasting
        full_models: dict[str, BaseTimeForecaster] = {}
        for model_name, factory in _make_model_factories(random_state=random_state):
            m = factory()
            m.fit(series)
            full_models[model_name] = m
        fitted_models[target] = full_models

    return TrendForecaster(
        series_map=series_map,
        fitted_models=fitted_models,
        best_model_by_target=best_model_by_target,
        leaderboard_by_target=leaderboard_by_target,
        backtest_by_target=backtest_by_target,
        historical_trends=trends,
        test_horizon=test_horizon,
    )


def _save_historical_trends_chart(trends: dict[str, Any], output_path: Path) -> None:
    ann_df = pd.DataFrame(trends["annual_trends"])
    seas_df = pd.DataFrame(trends["seasonality_profile"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=150)

    x = np.arange(len(ann_df))
    ax1.bar(x, ann_df["movie"], color="#E50914", label="Movies")
    ax1.bar(x, ann_df["tv_show"], bottom=ann_df["movie"], color="#2563EB", label="TV Shows")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ann_df["year"].astype(str), rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Titles Added")
    ax1.set_title("Historical Annual Netflix Additions (2008–2021)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax1_t = ax1.twinx()
    ax1_t.plot(
        x,
        ann_df["tv_share_pct"],
        color="#10B981",
        marker="o",
        linewidth=2.0,
        label="TV Show Share (%)",
    )
    ax1_t.set_ylabel("TV Show Share (%)", color="#10B981")
    ax1_t.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_t.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2)

    xm = np.arange(len(seas_df))
    ax2.bar(xm - 0.18, seas_df["avg_movie"], width=0.36, color="#E50914", label="Avg Movies / Mo")
    ax2.bar(xm + 0.18, seas_df["avg_tv_show"], width=0.36, color="#2563EB", label="Avg TV Shows / Mo")
    ax2.plot(
        xm,
        seas_df["avg_total"],
        color="#0F172A",
        marker="D",
        linewidth=2.0,
        label="Avg Total / Mo",
    )
    ax2.set_xticks(xm)
    ax2.set_xticklabels(seas_df["month_name"], fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Average Monthly Additions (2015–2021)")
    ax2.set_title("Calendar Month Seasonality Profile", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.2)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _save_model_comparison_chart(
    forecaster: TrendForecaster,
    output_path: Path,
) -> None:
    lb = pd.DataFrame(forecaster.leaderboard_by_target["All Content"])
    bt = forecaster.backtest_by_target["All Content"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=150)

    colors = [MODEL_COLORS.get(m, "#64748B") for m in lb["model_name"]]
    y_pos = np.arange(len(lb))
    bars = ax1.barh(y_pos, lb["rmse"], color=colors, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lb["model_name"], fontweight="bold", fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Holdout RMSE (Titles/Month, Lower is Better)")
    ax1.set_title("12-Month Holdout Benchmark (All Content)", fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_xlim(0, max(lb["rmse"]) * 1.28)
    for bar, (_, row) in zip(bars, lb.iterrows()):
        ax1.text(
            row["rmse"] + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"RMSE {row['rmse']:.1f} | MAE {row['mae']:.1f}",
            va="center",
            fontsize=8.2,
            fontweight="bold",
        )

    dates = bt["dates"]
    x = np.arange(len(dates))
    ax2.plot(x, bt["actual"], color="#0F172A", marker="o", linewidth=2.6, label="Actual", zorder=5)
    for m_name in lb["model_name"].head(3):
        ax2.plot(
            x,
            bt["predictions"][m_name],
            marker="s",
            markersize=4,
            linewidth=2.0,
            linestyle="--" if m_name != lb.iloc[0]["model_name"] else "-",
            color=MODEL_COLORS.get(m_name, "#64748B"),
            label=m_name,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(dates, rotation=35, ha="right", fontsize=8)
    ax2.set_ylabel("Monthly Additions")
    ax2.set_title("Chronological Backtest: Actual vs Forecast (2020-10 to 2021-09)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _save_forecast_horizon_chart(
    forecaster: TrendForecaster,
    horizon: int,
    output_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=150)

    hist_all = forecaster.series_map["All Content"].iloc[-36:]
    fc_all = forecaster.forecast("All Content", horizon=horizon)

    ax1.plot(hist_all.index, hist_all.to_numpy(), color="#0F172A", linewidth=2.2, label="Historical Actuals")
    ax1.plot(fc_all["date"], fc_all["predicted_titles"], color="#E50914", linewidth=2.4, marker="o", markersize=4, label=f"Forecast ({forecaster.best_model_by_target['All Content']})")
    ax1.fill_between(fc_all["date"], fc_all["lower_95"], fc_all["upper_95"], color="#E50914", alpha=0.14, label="95% Confidence Band")
    ax1.fill_between(fc_all["date"], fc_all["lower_80"], fc_all["upper_80"], color="#E50914", alpha=0.25, label="80% Confidence Band")
    ax1.axvline(hist_all.index[-1], color="#64748B", linestyle=":", linewidth=1.4)
    ax1.set_title(f"All Content: {horizon}-Month Release Trend Forecast", fontweight="bold")
    ax1.set_ylabel("Monthly Titles Added")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.tick_params(axis="x", rotation=25)

    for target in ("Movie", "TV Show"):
        hist_t = forecaster.series_map[target].iloc[-24:]
        fc_t = forecaster.forecast(target, horizon=horizon)
        col = TARGET_COLORS[target]
        ax2.plot(hist_t.index, hist_t.to_numpy(), color=col, linewidth=1.9, alpha=0.85, label=f"{target} (Hist)")
        ax2.plot(fc_t["date"], fc_t["predicted_titles"], color=col, linewidth=2.3, linestyle="--", marker="o", markersize=4, label=f"{target} (Forecast)")
    ax2.axvline(hist_all.index[-1], color="#64748B", linestyle=":", linewidth=1.4)
    ax2.set_title(f"Movie vs TV Show: {horizon}-Month Forecast Split", fontweight="bold")
    ax2.set_ylabel("Monthly Titles Added")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)
    ax2.tick_params(axis="x", rotation=25)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _save_seasonality_decomposition_chart(
    forecaster: TrendForecaster,
    output_path: Path,
) -> None:
    decomp = compute_additive_decomposition(forecaster.series_map["All Content"])
    imp_df = forecaster.get_feature_importance("All Content").head(10)

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.0), dpi=150)

    axes[0, 0].plot(decomp["date"], decomp["observed"], color="#0F172A", linewidth=1.7, label="Observed")
    axes[0, 0].plot(decomp["date"], decomp["trend"], color="#E50914", linewidth=2.3, label="12M Trend")
    axes[0, 0].set_title("Observed Series & Underlying Trend", fontweight="bold")
    axes[0, 0].grid(True, linestyle="--", alpha=0.35)
    axes[0, 0].legend(loc="upper left", fontsize=8.2)
    axes[0, 0].tick_params(axis="x", rotation=20)

    axes[0, 1].plot(decomp["date"], decomp["seasonal"], color="#2563EB", linewidth=1.8)
    axes[0, 1].axhline(0, color="#64748B", linestyle="--", linewidth=1.0)
    axes[0, 1].set_title("Extracted Additive Seasonality Component", fontweight="bold")
    axes[0, 1].grid(True, linestyle="--", alpha=0.35)
    axes[0, 1].tick_params(axis="x", rotation=20)

    axes[1, 0].bar(decomp["date"], decomp["residual"], width=22, color="#10B981", alpha=0.75)
    axes[1, 0].axhline(0, color="#0F172A", linewidth=1.0)
    axes[1, 0].set_title("Irregular / Residual Component", fontweight="bold")
    axes[1, 0].grid(True, linestyle="--", alpha=0.35)
    axes[1, 0].tick_params(axis="x", rotation=20)

    y_pos = np.arange(len(imp_df))
    axes[1, 1].barh(y_pos, imp_df["mean_importance"], color="#E50914", height=0.6)
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(imp_df["display_name"], fontsize=8.2)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_xlabel("Mean Tree Importance (RF + GBR)")
    axes[1, 1].set_title("Top Time-Based Feature Importances", fontweight="bold")
    axes[1, 1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_pipeline(
    dataset_path: Path | str | None = None,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    start_date: str = DEFAULT_MODELING_START,
    end_date: str = DEFAULT_MODELING_END,
    test_horizon: int = DEFAULT_TEST_HORIZON,
    forecast_horizon: int = DEFAULT_FORECAST_HORIZON,
    random_state: int = 42,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run full Task 5 pipeline: temporal prep, modeling, evaluation, future forecasts & charts."""
    raw_df = load_raw_dataset(dataset_path)
    if verbose:
        print(f"Loaded {len(raw_df):,} Netflix titles. Building monthly time series ({start_date}..{end_date})...")

    forecaster = fit_forecaster(
        raw_df,
        start_date=start_date,
        end_date=end_date,
        test_horizon=test_horizon,
        random_state=random_state,
    )

    out_artifacts = Path(artifacts_dir)
    out_reports = Path(reports_dir)
    out_reports.mkdir(parents=True, exist_ok=True)
    forecaster.save(out_artifacts)

    if verbose:
        print("Generating evaluation charts and future forecasts...")

    _save_historical_trends_chart(
        forecaster.historical_trends,
        out_reports / "historical_trends.png",
    )
    _save_model_comparison_chart(
        forecaster,
        out_reports / "model_comparison.png",
    )
    _save_forecast_horizon_chart(
        forecaster,
        horizon=forecast_horizon,
        output_path=out_reports / "forecast_horizon.png",
    )
    _save_seasonality_decomposition_chart(
        forecaster,
        out_reports / "seasonality_decomposition.png",
    )

    future_forecasts: dict[str, list[dict[str, Any]]] = {}
    for target in TARGET_SERIES:
        fc_df = forecaster.forecast(target=target, horizon=forecast_horizon)
        fc_out = fc_df.copy()
        fc_out["date"] = fc_out["date"].dt.strftime("%Y-%m-%d")
        future_forecasts[target] = fc_out.to_dict(orient="records")

    combined_fc = forecaster.forecast_combined_breakdown(horizon=forecast_horizon)
    combined_fc_out = combined_fc.copy()
    combined_fc_out["date"] = combined_fc_out["date"].dt.strftime("%Y-%m-%d")

    feature_importance = forecaster.get_feature_importance("All Content").to_dict(orient="records")

    report: dict[str, Any] = {
        "task": "Task 5 (Advanced) - Netflix Trend Forecasting Model",
        "modeling_window": {
            "start": start_date,
            "end": end_date,
            "total_months": int(len(forecaster.series_map["All Content"])),
            "test_horizon_months": int(test_horizon),
            "forecast_horizon_months": int(forecast_horizon),
        },
        "best_model_by_target": forecaster.best_model_by_target,
        "leaderboard_by_target": forecaster.leaderboard_by_target,
        "backtest_by_target": forecaster.backtest_by_target,
        "future_forecasts": future_forecasts,
        "combined_forecast": combined_fc_out.to_dict(orient="records"),
        "feature_importance": feature_importance,
        "historical_trends": forecaster.historical_trends,
    }

    (out_reports / REPORT_FILENAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def train_forecaster_for_app(
    dataset_path: Path | str | None = None,
    start_date: str = DEFAULT_MODELING_START,
    end_date: str = DEFAULT_MODELING_END,
    test_horizon: int = DEFAULT_TEST_HORIZON,
) -> TrendForecaster:
    """Fallback builder used by the Streamlit app when artifacts are missing."""
    raw_df = load_raw_dataset(dataset_path)
    return fit_forecaster(
        raw_df,
        start_date=start_date,
        end_date=end_date,
        test_horizon=test_horizon,
    )
