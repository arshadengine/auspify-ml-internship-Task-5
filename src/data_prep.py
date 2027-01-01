"""Time-based data preparation, feature engineering, and historical trend analysis for Task 5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = TASK_DIR.parent
DEFAULT_DATASET_PATH = (
    TASK_DIR / "Dataset.csv"
    if (TASK_DIR / "Dataset.csv").exists()
    else WORKSPACE_DIR / "Dataset.csv"
)

ID_COLUMNS: tuple[str, ...] = ("show_id",)
TARGET_SERIES: tuple[str, ...] = ("All Content", "Movie", "TV Show")
DEFAULT_MODELING_START = "2015-01-01"
DEFAULT_MODELING_END = "2021-09-01"

TIME_FEATURE_COLUMNS: list[str] = [
    "time_idx",
    "time_idx_log",
    "month_sin",
    "month_cos",
    "quarter_sin",
    "quarter_cos",
    "is_q4",
    "is_midyear_peak",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "roll_mean_3",
    "roll_std_3",
    "roll_mean_6",
    "roll_mean_12",
    "roll_std_12",
    "ewm_mean_3",
    "diff_1",
    "yoy_diff",
]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "time_idx": "Linear Trend Index (Months)",
    "time_idx_log": "Log Growth Trend Index",
    "month_sin": "Month Seasonality (Sin)",
    "month_cos": "Month Seasonality (Cos)",
    "quarter_sin": "Quarter Cycle (Sin)",
    "quarter_cos": "Quarter Cycle (Cos)",
    "is_q4": "Q4 Holiday Release Flag",
    "is_midyear_peak": "Mid-Year Surge Flag (Jun-Jul)",
    "lag_1": "Lag 1 Month (t-1)",
    "lag_2": "Lag 2 Months (t-2)",
    "lag_3": "Lag 3 Months (t-3)",
    "lag_6": "Lag 6 Months (t-6)",
    "lag_12": "Lag 12 Months (t-12 YoY)",
    "roll_mean_3": "3-Month Rolling Mean",
    "roll_std_3": "3-Month Rolling Volatility",
    "roll_mean_6": "6-Month Rolling Mean",
    "roll_mean_12": "12-Month Rolling Mean",
    "roll_std_12": "12-Month Rolling Volatility",
    "ewm_mean_3": "EWMA Momentum (alpha=0.5)",
    "diff_1": "Month-over-Month Momentum",
    "yoy_diff": "Year-over-Year Shift (t-1 vs t-12)",
}

MONTH_NAMES = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


def load_raw_dataset(dataset_path: Path | str | None = None) -> pd.DataFrame:
    """Load the Netflix dataset from disk and validate required columns."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    required = {
        "type",
        "title",
        "director",
        "country",
        "date_added",
        "release_year",
        "rating",
        "duration",
        "listed_in",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def prepare_temporal_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse temporal attributes and exclude identifier columns (`show_id`).

    Drops records with unparseable `date_added` values and derives calendar
    columns alongside catalog freshness lag (`added_year - release_year`).
    """
    clean = df.copy()
    for col in ID_COLUMNS:
        if col in clean.columns:
            clean = clean.drop(columns=[col])

    clean["date_added_dt"] = pd.to_datetime(
        clean["date_added"].astype(str).str.strip(), errors="coerce"
    )
    clean = clean.dropna(subset=["date_added_dt"]).copy()

    clean["added_year"] = clean["date_added_dt"].dt.year.astype(int)
    clean["added_month"] = clean["date_added_dt"].dt.month.astype(int)
    clean["added_quarter"] = clean["date_added_dt"].dt.quarter.astype(int)
    clean["added_dayofweek"] = clean["date_added_dt"].dt.day_of_week.astype(int)
    clean["year_month"] = clean["date_added_dt"].dt.to_period("M").astype(str)
    clean["month_start"] = clean["date_added_dt"].dt.to_period("M").dt.to_timestamp()

    rel_year = pd.to_numeric(clean["release_year"], errors="coerce").fillna(
        clean["added_year"]
    )
    clean["release_year"] = rel_year.astype(int)
    clean["catalog_lag_years"] = (clean["added_year"] - clean["release_year"]).clip(
        lower=0
    )
    return clean


def build_monthly_series(
    df: pd.DataFrame,
    target: str = "All Content",
    start_date: str | None = DEFAULT_MODELING_START,
    end_date: str | None = DEFAULT_MODELING_END,
) -> pd.Series:
    """
    Aggregate Netflix catalog additions into a continuous monthly (`MS`) series.

    Parameters
    ----------
    df:
        Raw or temporally prepared Netflix DataFrame.
    target:
        One of `"All Content"`, `"Movie"`, or `"TV Show"`.
    start_date, end_date:
        Optional inclusive month-start bounds (`YYYY-MM-DD`).
    """
    if target not in TARGET_SERIES:
        raise ValueError(f"Unsupported target '{target}'. Expected one of {TARGET_SERIES}.")

    temp = df if "date_added_dt" in df.columns else prepare_temporal_records(df)
    if target != "All Content":
        temp = temp[temp["type"] == target]

    if temp.empty:
        raise ValueError(f"No temporal records found for target '{target}'.")

    monthly = temp.set_index("date_added_dt").resample("MS").size().astype(float)
    min_dt = pd.Timestamp(start_date) if start_date else monthly.index.min()
    max_dt = pd.Timestamp(end_date) if end_date else monthly.index.max()
    full_index = pd.date_range(start=min_dt, end=max_dt, freq="MS")
    series = monthly.reindex(full_index, fill_value=0.0)
    series.name = target
    series.index.name = "date"
    return series


def build_feature_row(
    history: np.ndarray,
    dt: pd.Timestamp,
    start_dt: pd.Timestamp,
) -> dict[str, float]:
    """
    Construct a single leak-free time-based feature vector for timestamp `dt`.

    Uses only strictly prior observations in `history` (ending at `t - 1`)
    and deterministic calendar encodings of `dt`.
    """
    if len(history) < 12:
        raise ValueError(
            f"At least 12 historical months are required to compute lag_12; got {len(history)}."
        )

    time_idx = float((dt.year - start_dt.year) * 12 + (dt.month - start_dt.month))
    month = int(dt.month)
    quarter = int((month - 1) // 3 + 1)

    lag_1 = float(history[-1])
    lag_2 = float(history[-2])
    lag_3 = float(history[-3])
    lag_6 = float(history[-6])
    lag_12 = float(history[-12])

    recent_3 = history[-3:]
    recent_6 = history[-6:]
    recent_12 = history[-12:]

    # Exponentially weighted moving average (alpha = 0.5) over up to 6 prior steps
    alpha = 0.5
    ewm_val = float(recent_6[0])
    for val in recent_6[1:]:
        ewm_val = alpha * float(val) + (1.0 - alpha) * ewm_val

    return {
        "time_idx": time_idx,
        "time_idx_log": float(np.log1p(max(0.0, time_idx))),
        "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
        "quarter_sin": float(np.sin(2.0 * np.pi * quarter / 4.0)),
        "quarter_cos": float(np.cos(2.0 * np.pi * quarter / 4.0)),
        "is_q4": 1.0 if month in (10, 11, 12) else 0.0,
        "is_midyear_peak": 1.0 if month in (6, 7) else 0.0,
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_6": lag_6,
        "lag_12": lag_12,
        "roll_mean_3": float(np.mean(recent_3)),
        "roll_std_3": float(np.std(recent_3)),
        "roll_mean_6": float(np.mean(recent_6)),
        "roll_mean_12": float(np.mean(recent_12)),
        "roll_std_12": float(np.std(recent_12)),
        "ewm_mean_3": ewm_val,
        "diff_1": lag_1 - lag_2,
        "yoy_diff": lag_1 - lag_12,
    }


def build_supervised_frame(
    series: pd.Series,
    min_history: int = 12,
) -> tuple[pd.DataFrame, np.ndarray, pd.DatetimeIndex]:
    """Convert a monthly time series into supervised (X, y, dates) without leakage."""
    if min_history < 12:
        raise ValueError("min_history must be >= 12 to populate lag_12 features.")
    if len(series) <= min_history:
        raise ValueError(
            f"Series length ({len(series)}) must exceed min_history ({min_history})."
        )

    vals = series.to_numpy(dtype=float)
    start_dt = pd.Timestamp(series.index[0])
    rows: list[dict[str, float]] = []
    targets: list[float] = []
    dates: list[pd.Timestamp] = []

    for i in range(min_history, len(series)):
        dt = pd.Timestamp(series.index[i])
        rows.append(build_feature_row(vals[:i], dt, start_dt))
        targets.append(float(vals[i]))
        dates.append(dt)

    X = pd.DataFrame(rows, columns=TIME_FEATURE_COLUMNS)
    y = np.asarray(targets, dtype=float)
    return X, y, pd.DatetimeIndex(dates)


def compute_additive_decomposition(
    series: pd.Series,
    period: int = 12,
) -> pd.DataFrame:
    """
    Compute an additive Trend + Seasonal + Residual decomposition.

    Uses a centered 2x12 moving average for the smooth trend component and
    averages detrended calendar-month effects for the seasonal component.
    """
    vals = series.astype(float)
    if period == 12:
        # 2x12 centered moving average aligns even-period seasonal trend cleanly
        trend = vals.rolling(window=12, center=True).mean()
        trend = trend.rolling(window=2, min_periods=1).mean()
    else:
        trend = vals.rolling(window=period, center=True, min_periods=1).mean()

    detrended = vals - trend
    month_idx = series.index.month
    seasonal_map = detrended.groupby(month_idx).mean()
    seasonal_map = seasonal_map - seasonal_map.mean()
    seasonal = pd.Series([float(seasonal_map.get(m, 0.0)) for m in month_idx], index=series.index)
    residual = vals - trend - seasonal

    return pd.DataFrame(
        {
            "date": series.index,
            "year_month": series.index.strftime("%Y-%m"),
            "observed": vals.to_numpy(),
            "trend": trend.to_numpy(),
            "seasonal": seasonal.to_numpy(),
            "residual": residual.to_numpy(),
        }
    )


def analyze_historical_trends(df: pd.DataFrame) -> dict[str, Any]:
    """Produce structured historical release trend & seasonality insights."""
    temp = prepare_temporal_records(df)

    # 1. Annual growth & format shift (2008..2021)
    ann = (
        temp.groupby(["added_year", "type"])
        .size()
        .unstack(fill_value=0)
        .sort_index()
    )
    for col in ("Movie", "TV Show"):
        if col not in ann.columns:
            ann[col] = 0
    ann["total"] = ann["Movie"] + ann["TV Show"]
    ann["tv_share_pct"] = np.where(
        ann["total"] > 0, (ann["TV Show"] / ann["total"]) * 100.0, 0.0
    )
    ann["yoy_growth_pct"] = ann["total"].pct_change() * 100.0

    annual_trends: list[dict[str, Any]] = []
    for yr, row in ann.iterrows():
        yoy = None if pd.isna(row["yoy_growth_pct"]) else round(float(row["yoy_growth_pct"]), 1)
        annual_trends.append(
            {
                "year": int(yr),
                "total": int(row["total"]),
                "movie": int(row["Movie"]),
                "tv_show": int(row["TV Show"]),
                "tv_share_pct": round(float(row["tv_share_pct"]), 1),
                "yoy_growth_pct": yoy,
            }
        )

    # 2. Monthly seasonality across modern continuous window (2015+)
    modern = temp[temp["date_added_dt"] >= pd.Timestamp(DEFAULT_MODELING_START)].copy()
    if modern.empty:
        modern = temp.copy()

    monthly_all = build_monthly_series(
        temp,
        target="All Content",
        start_date=str(modern["month_start"].min().date()),
        end_date=str(modern["month_start"].max().date()),
    )
    monthly_movie = build_monthly_series(
        temp,
        target="Movie",
        start_date=str(modern["month_start"].min().date()),
        end_date=str(modern["month_start"].max().date()),
    )
    monthly_tv = build_monthly_series(
        temp,
        target="TV Show",
        start_date=str(modern["month_start"].min().date()),
        end_date=str(modern["month_start"].max().date()),
    )

    overall_monthly_mean = float(monthly_all.mean()) if len(monthly_all) else 1.0
    seasonality_profile: list[dict[str, Any]] = []
    for m_num in range(1, 13):
        m_all = float(monthly_all[monthly_all.index.month == m_num].mean())
        m_mov = float(monthly_movie[monthly_movie.index.month == m_num].mean())
        m_tv = float(monthly_tv[monthly_tv.index.month == m_num].mean())
        seasonality_profile.append(
            {
                "month_num": m_num,
                "month_name": MONTH_NAMES[m_num - 1],
                "avg_total": round(m_all, 1),
                "avg_movie": round(m_mov, 1),
                "avg_tv_show": round(m_tv, 1),
                "seasonal_index": round(m_all / max(overall_monthly_mean, 1e-6), 3),
            }
        )

    # 3. Top 6 genres over 2015..2021
    exploded = modern.assign(genre=modern["listed_in"].fillna("").str.split(", ")).explode("genre")
    exploded = exploded[exploded["genre"] != ""]
    top_genres = exploded["genre"].value_counts().head(6).index.tolist()
    genre_yr = (
        exploded[exploded["genre"].isin(top_genres)]
        .groupby(["added_year", "genre"])
        .size()
        .reset_index(name="count")
        .sort_values(["added_year", "count"], ascending=[True, False])
    )
    genre_trends = [
        {"year": int(r["added_year"]), "genre": str(r["genre"]), "count": int(r["count"])}
        for _, r in genre_yr.iterrows()
    ]

    # 4. Catalog freshness (addition year vs release year lag)
    fresh = (
        modern.groupby("added_year")
        .agg(
            mean_lag_years=("catalog_lag_years", "mean"),
            median_lag_years=("catalog_lag_years", "median"),
            same_year_pct=("catalog_lag_years", lambda s: float((s <= 1).mean() * 100.0)),
            titles=("catalog_lag_years", "size"),
        )
        .reset_index()
        .sort_values("added_year")
    )
    freshness_trends = [
        {
            "year": int(r["added_year"]),
            "mean_lag_years": round(float(r["mean_lag_years"]), 2),
            "median_lag_years": round(float(r["median_lag_years"]), 1),
            "fresh_within_1yr_pct": round(float(r["same_year_pct"]), 1),
            "titles": int(r["titles"]),
        }
        for _, r in fresh.iterrows()
    ]

    peak_month_dt = monthly_all.idxmax()
    peak_year_row = max(annual_trends, key=lambda r: r["total"])

    dataset_summary = {
        "total_rows": int(len(df)),
        "parsed_temporal_rows": int(len(temp)),
        "excluded_id_columns": list(ID_COLUMNS),
        "date_min": str(temp["date_added_dt"].min().date()),
        "date_max": str(temp["date_added_dt"].max().date()),
        "modeling_start": str(monthly_all.index.min().strftime("%Y-%m")),
        "modeling_end": str(monthly_all.index.max().strftime("%Y-%m")),
        "modeling_months": int(len(monthly_all)),
        "modeling_zero_months": int((monthly_all == 0).sum()),
        "movie_total": int((temp["type"] == "Movie").sum()),
        "tv_show_total": int((temp["type"] == "TV Show").sum()),
        "peak_month_label": peak_month_dt.strftime("%Y-%m"),
        "peak_month_count": int(monthly_all.max()),
        "peak_year": int(peak_year_row["year"]),
        "peak_year_count": int(peak_year_row["total"]),
        "time_feature_count": len(TIME_FEATURE_COLUMNS),
        "time_features": list(TIME_FEATURE_COLUMNS),
    }

    return {
        "dataset_summary": dataset_summary,
        "annual_trends": annual_trends,
        "seasonality_profile": seasonality_profile,
        "genre_trends": genre_trends,
        "freshness_trends": freshness_trends,
    }
