"""Dedicated Streamlit web app: Task 5 - Netflix Trend Forecasting Model."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

TASK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK_DIR))

from src.data_prep import (
    DEFAULT_DATASET_PATH,
    FEATURE_DISPLAY_NAMES,
    TARGET_SERIES,
    TIME_FEATURE_COLUMNS,
    build_supervised_frame,
    compute_additive_decomposition,
    load_raw_dataset,
)
from src.forecasting import (
    ARTIFACT_FILENAME,
    ARTIFACTS_DIR,
    MODEL_COLORS,
    REPORT_FILENAME,
    REPORTS_DIR,
    TARGET_COLORS,
    TrendForecaster,
    run_pipeline,
    train_forecaster_for_app,
)

st.set_page_config(
    page_title="Netflix Trend Forecasting Model",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "light"


def get_theme_css(mode: str) -> str:
    is_dark = mode == "dark"
    bg = (
        "radial-gradient(circle at 90% 4%, rgba(229, 9, 20, 0.14), transparent 38%), #0A0C12"
        if is_dark
        else "radial-gradient(circle at 90% 4%, rgba(229, 9, 20, 0.08), transparent 38%), #F8FAFC"
    )
    sidebar_bg = "#0F131D" if is_dark else "#FFFFFF"
    card_bg = "#131722" if is_dark else "#FFFFFF"
    hero_bg = (
        "linear-gradient(135deg, rgba(229, 9, 20, 0.16) 0%, rgba(18, 22, 34, 0.96) 58%)"
        if is_dark
        else "linear-gradient(135deg, rgba(229, 9, 20, 0.10) 0%, rgba(255, 255, 255, 0.98) 58%)"
    )
    text_main = "#F3F4F6" if is_dark else "#0F172A"
    text_muted = "#9CA3AF" if is_dark else "#475569"
    border_col = "rgba(255, 255, 255, 0.09)" if is_dark else "rgba(15, 23, 42, 0.10)"
    pill_bg = "rgba(255, 255, 255, 0.06)" if is_dark else "rgba(15, 23, 42, 0.05)"
    shared_bg = "rgba(16, 185, 129, 0.14)" if is_dark else "rgba(16, 185, 129, 0.12)"
    shared_text = "#6EE7B7" if is_dark else "#047857"
    info_bg = "rgba(37, 99, 235, 0.14)" if is_dark else "rgba(37, 99, 235, 0.09)"
    info_text = "#93C5FD" if is_dark else "#1D4ED8"

    button_bg = "#1C2233" if is_dark else "#FFFFFF"
    button_text = "#F3F4F6" if is_dark else "#0F172A"
    input_bg = "#161B28" if is_dark else "#FFFFFF"
    expander_bg = "#131722" if is_dark else "#FFFFFF"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"] {{
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
  background: {bg};
  color: {text_main};
}}

header[data-testid="stHeader"] {{
  background: transparent !important;
  color: {text_main} !important;
}}
header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] span, [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] span, [data-testid="stExpandSidebarButton"] svg {{
  color: {text_main} !important;
  fill: {text_main} !important;
}}

[data-testid="stSidebar"] {{
  background: {sidebar_bg};
  border-right: 1px solid {border_col};
}}

[data-testid="stSidebar"] *, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp label {{
  color: {text_main};
}}
[data-testid="stSidebar"] code, .stApp code {{
  background-color: {pill_bg} !important;
  color: {text_main} !important;
  padding: 0.12rem 0.38rem !important;
  border-radius: 5px !important;
}}

.stButton > button, .stDownloadButton > button {{
  background-color: {button_bg} !important;
  color: {button_text} !important;
  border: 1px solid {border_col} !important;
  font-weight: 600 !important;
  border-radius: 10px !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: #E50914 !important;
  color: #E50914 !important;
}}

[data-testid="stTabs"] [role="tab"],
[data-testid="stTabs"] [role="tab"] *,
[data-testid="stTab"],
[data-testid="stTab"] * {{
  color: {text_muted} !important;
  font-weight: 600 !important;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"] * {{
  color: #E50914 !important;
}}

[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-testid="stSelectbox"] input[role="combobox"],
[data-testid="stMultiSelect"] input[role="combobox"],
[data-baseweb="select"] > div,
[data-baseweb="select"] > div > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {{
  background-color: {input_bg} !important;
  color: {text_main} !important;
}}
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-testid="stTextInput"] > div > div,
[data-testid="stNumberInput"] > div > div {{
  border: 1px solid {border_col} !important;
  border-radius: 10px !important;
}}
[data-testid="stSelectbox"] [role="group"] *,
[data-testid="stMultiSelect"] [role="group"] * {{
  color: {text_main} !important;
}}
[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg {{
  fill: {text_muted} !important;
  color: {text_muted} !important;
}}

[data-testid="stExpander"] {{
  background-color: {expander_bg} !important;
  border: 1px solid {border_col} !important;
  border-radius: 12px !important;
}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{
  color: {text_main} !important;
}}

.hero-banner {{
  background: {hero_bg};
  border: 1px solid {border_col};
  border-radius: 16px;
  padding: 1.25rem 1.5rem;
  margin-bottom: 1.15rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
}}
.hero-left {{ display: flex; align-items: center; gap: 1rem; }}
.hero-icon {{
  width: 44px; height: 44px; border-radius: 12px;
  background: linear-gradient(135deg, #E50914, #9B060D);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 8px 24px rgba(229, 9, 20, 0.35);
  flex-shrink: 0;
}}
.hero-title {{ font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: {text_main}; }}
.hero-sub {{ font-size: 0.86rem; color: {text_muted}; margin: 0.15rem 0 0 0; }}
.hero-pills {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
.hero-pill {{
  background: {pill_bg};
  border: 1px solid {border_col};
  border-radius: 999px;
  padding: 0.32rem 0.78rem;
  font-size: 0.76rem;
  font-weight: 600;
  color: {text_main};
  font-family: 'JetBrains Mono', monospace;
}}
.hero-pill-safe {{
  background: {shared_bg};
  border-color: rgba(16, 185, 129, 0.38);
  color: {shared_text};
}}

.eval-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.25rem;
}}
.eval-kpi {{
  background: {card_bg};
  border: 1px solid {border_col};
  border-radius: 12px;
  padding: 1rem 1.15rem;
}}
.eval-kpi-label {{ font-size: 0.74rem; color: {text_muted}; text-transform: uppercase; letter-spacing: 0.05em; }}
.eval-kpi-val {{ font-family: 'JetBrains Mono', monospace; font-size: 1.45rem; font-weight: 700; color: {text_main}; margin-top: 0.25rem; }}
.eval-kpi-note {{ font-size: 0.76rem; color: {shared_text}; margin-top: 0.22rem; }}

.pred-card {{
  background: {card_bg};
  border: 1px solid {border_col};
  border-radius: 16px;
  padding: 1.25rem 1.45rem;
  margin-bottom: 1rem;
}}
.pred-badge {{
  display: inline-block;
  padding: 0.25rem 0.75rem;
  border-radius: 999px;
  font-size: 0.75rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  font-family: 'JetBrains Mono', monospace;
}}
.pred-main {{
  font-size: 1.65rem;
  font-weight: 800;
  color: {text_main};
  margin: 0.45rem 0 0.25rem 0;
  letter-spacing: -0.02em;
}}
.pred-sub {{
  font-size: 0.88rem;
  color: {text_muted};
  margin-bottom: 0.2rem;
}}

.info-banner {{
  background: {info_bg};
  border: 1px solid rgba(37, 99, 235, 0.32);
  border-radius: 12px;
  padding: 0.9rem 1.1rem;
  color: {info_text};
  font-size: 0.86rem;
  margin-bottom: 1rem;
}}
</style>
"""


@st.cache_resource
def get_forecaster() -> TrendForecaster:
    artifact_file = ARTIFACTS_DIR / ARTIFACT_FILENAME
    if artifact_file.exists():
        try:
            return TrendForecaster.load(ARTIFACTS_DIR)
        except Exception:
            pass
    return train_forecaster_for_app()


@st.cache_data
def get_report() -> dict:
    report_file = REPORTS_DIR / REPORT_FILENAME
    if not report_file.exists():
        return run_pipeline()
    return json.loads(report_file.read_text(encoding="utf-8"))


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_raw_dataset(DEFAULT_DATASET_PATH)


forecaster = get_forecaster()
report = get_report()
raw_df = get_dataset()

trends = report["historical_trends"]
summary = trends["dataset_summary"]
mod_window = report["modeling_window"]
all_best_name = report["best_model_by_target"]["All Content"]
all_best_row = report["leaderboard_by_target"]["All Content"][0]

st.markdown(get_theme_css(st.session_state.theme_mode), unsafe_allow_html=True)

_, theme_col = st.columns([8, 1.4])
with theme_col:
    next_label = "Light Mode" if st.session_state.theme_mode == "dark" else "Dark Mode"
    if st.button(next_label, width="stretch", key="theme_toggle_btn"):
        st.session_state.theme_mode = "light" if st.session_state.theme_mode == "dark" else "dark"
        st.rerun()

st.html(
    f'<div class="hero-banner">'
    f'<div class="hero-left">'
    f'<div class="hero-icon" aria-hidden="true">'
    f'<span style="color:#FFFFFF;font-weight:900;font-size:1.15rem;">N</span></div>'
    f'<div><h1 class="hero-title">Netflix Trend Forecasting Model</h1>'
    f'<p class="hero-sub">Time-Based Feature Engineering &middot; Historical Trend Analysis &middot; Multi-Horizon Forecasting</p></div></div>'
    f'<div class="hero-pills">'
    f'<span class="hero-pill">Titles: {summary["total_rows"]:,}</span>'
    f'<span class="hero-pill">Window: {mod_window["start"][:7]} &rarr; {mod_window["end"][:7]}</span>'
    f'<span class="hero-pill">Best: {html.escape(all_best_name)}</span>'
    f'<span class="hero-pill">MAE: {all_best_row["mae"]:.1f}/mo</span>'
    f'<span class="hero-pill">MAPE: {all_best_row["mape_pct"]:.1f}%</span>'
    f'<span class="hero-pill hero-pill-safe">Time-Series ML</span>'
    f'</div></div>'
)

with st.sidebar:
    st.markdown("### Forecast Controls")
    selected_target = st.selectbox(
        "Content Segment Target",
        options=list(TARGET_SERIES),
        index=0,
        key="sidebar_target",
        help="Choose whether to forecast total catalog additions, Movies only, or TV Shows only.",
    )

    target_leaderboard = report["leaderboard_by_target"][selected_target]
    target_best_model = report["best_model_by_target"][selected_target]
    target_best_metrics = target_leaderboard[0]
    model_names = [row["model_name"] for row in target_leaderboard]

    selected_model_choice = st.selectbox(
        "Forecasting Model",
        options=["Auto (Best Holdout Model)"] + model_names,
        index=0,
        key="sidebar_model",
        help="Use the top-ranked model or compare another benchmarked model interactively.",
    )
    active_model_name = (
        target_best_model
        if selected_model_choice == "Auto (Best Holdout Model)"
        else selected_model_choice
    )
    active_model_metrics = next(
        r for r in target_leaderboard if r["model_name"] == active_model_name
    )

    forecast_horizon = st.slider(
        "Forecast Horizon (Months Ahead)",
        min_value=3,
        max_value=24,
        value=12,
        step=1,
        key="sidebar_horizon",
    )

    history_lookback = st.slider(
        "Historical Context Window (Months)",
        min_value=18,
        max_value=int(mod_window["total_months"]),
        value=42,
        step=6,
        key="sidebar_lookback",
    )

    interval_mode = st.selectbox(
        "Prediction Uncertainty Bands",
        options=["80% & 95% Intervals", "95% Interval Only", "Point Forecast Only"],
        index=0,
        key="sidebar_intervals",
    )

    st.divider()
    st.markdown("### Active Target Summary")
    st.markdown(
        f"- **Target Series:** `{selected_target}`\n"
        f"- **Active Model:** `{active_model_name}`\n"
        f"- **12M Holdout MAE:** `{active_model_metrics['mae']:.2f}` titles/mo\n"
        f"- **12M Holdout RMSE:** `{active_model_metrics['rmse']:.2f}`\n"
        f"- **MASE vs Naive:** `{active_model_metrics['mase']:.3f}`\n"
        f"- **Walk-Forward CV RMSE:** `{active_model_metrics['cv_rmse']:.2f}`"
    )

is_dark = st.session_state.theme_mode == "dark"
chart_text = "#E5E7EB" if is_dark else "#1E293B"
grid_col = "rgba(255,255,255,0.08)" if is_dark else "rgba(15,23,42,0.08)"

tab_forecast, tab_history, tab_eval, tab_features = st.tabs(
    [
        "Future Forecast Simulator",
        "Historical Trend Analysis",
        "Model Evaluation & Backtest",
        "Time Features & Decomposition",
    ]
)

with tab_forecast:
    fc_df = forecaster.forecast(
        target=selected_target,
        horizon=forecast_horizon,
        model_name=active_model_name,
    )
    hist_series = forecaster.series_map[selected_target]
    hist_recent = hist_series.iloc[-history_lookback:]
    prior_same_len = hist_series.iloc[-min(len(hist_series), forecast_horizon) :]

    total_projected = float(fc_df["predicted_titles"].sum())
    avg_projected = float(fc_df["predicted_titles"].mean())
    peak_idx = int(fc_df["predicted_titles"].idxmax())
    peak_row = fc_df.loc[peak_idx]
    recent_12_avg = float(hist_series.iloc[-12:].mean())
    delta_vs_recent = ((avg_projected - recent_12_avg) / max(recent_12_avg, 1.0)) * 100.0
    target_color = TARGET_COLORS.get(selected_target, "#E50914")

    st.html(
        f'<div class="pred-card">'
        f'<span class="pred-badge" style="color:{target_color};background:{target_color}22;border:1px solid {target_color}55;">'
        f'{html.escape(selected_target)} &middot; {html.escape(active_model_name)}</span>'
        f'<div class="pred-main">{total_projected:,.0f} Projected Additions Over Next {forecast_horizon} Months</div>'
        f'<div class="pred-sub">Forecasting from <strong>{fc_df["year_month"].iloc[0]}</strong> to '
        f'<strong>{fc_df["year_month"].iloc[-1]}</strong> &middot; Monthly pace of '
        f'<strong>{avg_projected:.1f}</strong> titles/mo ({delta_vs_recent:+.1f}% vs trailing 12-month avg of {recent_12_avg:.1f}).</div>'
        f'</div>'
    )

    st.html(
        f'<div class="eval-kpi-grid">'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Cumulative Forecast ({forecast_horizon}M)</div>'
        f'<div class="eval-kpi-val">{total_projected:,.0f}</div>'
        f'<div class="eval-kpi-note">Total projected {html.escape(selected_target.lower())} titles</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Monthly Average Pace</div>'
        f'<div class="eval-kpi-val">{avg_projected:.1f}</div>'
        f'<div class="eval-kpi-note">{delta_vs_recent:+.1f}% vs trailing 12M actuals</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Peak Forecast Month</div>'
        f'<div class="eval-kpi-val">{html.escape(str(peak_row["year_month"]))}</div>'
        f'<div class="eval-kpi-note">{peak_row["predicted_titles"]:.1f} projected titles</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Holdout Accuracy (RMSE / MAE)</div>'
        f'<div class="eval-kpi-val">{active_model_metrics["rmse"]:.1f} / {active_model_metrics["mae"]:.1f}</div>'
        f'<div class="eval-kpi-note">MAPE {active_model_metrics["mape_pct"]:.1f}% &middot; MASE {active_model_metrics["mase"]:.3f}</div></div>'
        f'</div>'
    )

    hist_plot_df = pd.DataFrame(
        {
            "date": hist_recent.index,
            "year_month": hist_recent.index.strftime("%Y-%m"),
            "titles": hist_recent.to_numpy(dtype=float),
            "Series": "Historical Actuals",
        }
    )
    fc_plot_df = pd.DataFrame(
        {
            "date": fc_df["date"],
            "year_month": fc_df["year_month"],
            "titles": fc_df["predicted_titles"],
            "lower_80": fc_df["lower_80"],
            "upper_80": fc_df["upper_80"],
            "lower_95": fc_df["lower_95"],
            "upper_95": fc_df["upper_95"],
            "Series": "Future Forecast",
        }
    )
    combined_line_df = pd.concat(
        [
            hist_plot_df[["date", "year_month", "titles", "Series"]],
            fc_plot_df[["date", "year_month", "titles", "Series"]],
        ],
        ignore_index=True,
    )

    layers = []
    if interval_mode == "80% & 95% Intervals":
        layers.append(
            alt.Chart(fc_plot_df)
            .mark_area(opacity=0.14, color=target_color)
            .encode(
                x=alt.X("date:T", title="Month"),
                y=alt.Y("lower_95:Q", title="Monthly Titles Added"),
                y2="upper_95:Q",
                tooltip=[
                    "year_month:N",
                    alt.Tooltip("lower_95:Q", title="95% Lower", format=".1f"),
                    alt.Tooltip("upper_95:Q", title="95% Upper", format=".1f"),
                ],
            )
        )
        layers.append(
            alt.Chart(fc_plot_df)
            .mark_area(opacity=0.25, color=target_color)
            .encode(
                x=alt.X("date:T"),
                y="lower_80:Q",
                y2="upper_80:Q",
                tooltip=[
                    "year_month:N",
                    alt.Tooltip("lower_80:Q", title="80% Lower", format=".1f"),
                    alt.Tooltip("upper_80:Q", title="80% Upper", format=".1f"),
                ],
            )
        )
    elif interval_mode == "95% Interval Only":
        layers.append(
            alt.Chart(fc_plot_df)
            .mark_area(opacity=0.18, color=target_color)
            .encode(
                x=alt.X("date:T", title="Month"),
                y=alt.Y("lower_95:Q", title="Monthly Titles Added"),
                y2="upper_95:Q",
            )
        )

    line_chart = (
        alt.Chart(combined_line_df)
        .mark_line(point=True, strokeWidth=2.6)
        .encode(
            x=alt.X("date:T", title="Month"),
            y=alt.Y("titles:Q", title="Monthly Titles Added"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Historical Actuals", "Future Forecast"],
                    range=["#475569" if not is_dark else "#94A3B8", target_color],
                ),
            ),
            strokeDash=alt.StrokeDash(
                "Series:N",
                scale=alt.Scale(
                    domain=["Historical Actuals", "Future Forecast"],
                    range=[[1, 0], [6, 4]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("year_month:N", title="Month"),
                "Series:N",
                alt.Tooltip("titles:Q", title="Titles", format=".1f"),
            ],
        )
    )
    layers.append(line_chart)

    cutoff_df = pd.DataFrame({"cutoff": [hist_recent.index[-1]]})
    layers.append(
        alt.Chart(cutoff_df)
        .mark_rule(strokeDash=[4, 4], color="#94A3B8", strokeWidth=1.5)
        .encode(x="cutoff:T")
    )

    forecast_layered = (
        alt.layer(*layers)
        .properties(height=410)
        .interactive()
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        .configure_legend(labelColor=chart_text, titleColor=chart_text)
    )
    st.altair_chart(
        forecast_layered,
        width="stretch",
        alt=f"Historical actuals and {forecast_horizon}-month forecast for {selected_target} using {active_model_name}",
    )

    st.subheader("Projected Movie vs TV Show Breakdown")
    combined_fc = forecaster.forecast_combined_breakdown(horizon=forecast_horizon)
    split_long = combined_fc.melt(
        id_vars=["date", "year_month", "projected_tv_share_pct"],
        value_vars=["movie_forecast", "tv_show_forecast"],
        var_name="Format",
        value_name="Projected Titles",
    )
    split_long["Format"] = split_long["Format"].replace(
        {"movie_forecast": "Movie", "tv_show_forecast": "TV Show"}
    )
    split_chart = (
        alt.Chart(split_long)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("year_month:N", title="Forecast Month"),
            y=alt.Y("Projected Titles:Q", title="Projected Monthly Additions"),
            color=alt.Color(
                "Format:N",
                scale=alt.Scale(domain=["Movie", "TV Show"], range=["#2563EB", "#10B981"]),
            ),
            tooltip=[
                alt.Tooltip("year_month:N", title="Month"),
                "Format:N",
                alt.Tooltip("Projected Titles:Q", format=".1f"),
                alt.Tooltip("projected_tv_share_pct:Q", title="TV Share (%)", format=".1f"),
            ],
        )
        .properties(height=280)
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        .configure_legend(labelColor=chart_text, titleColor=chart_text)
    )
    st.altair_chart(
        split_chart,
        width="stretch",
        alt=f"Stacked monthly forecast comparing Movie and TV Show additions over {forecast_horizon} months",
    )

    st.subheader("Monthly Forecast Schedule")
    display_fc = fc_df[
        [
            "year_month",
            "horizon_step",
            "model_name",
            "predicted_titles",
            "lower_80",
            "upper_80",
            "lower_95",
            "upper_95",
        ]
    ].rename(
        columns={
            "year_month": "Month",
            "horizon_step": "Step",
            "model_name": "Model",
            "predicted_titles": "Point Forecast",
            "lower_80": "80% Low",
            "upper_80": "80% High",
            "lower_95": "95% Low",
            "upper_95": "95% High",
        }
    )
    st.dataframe(
        display_fc,
        width="stretch",
        hide_index=True,
        alt=f"Monthly forecast table with 80% and 95% confidence bounds for {selected_target}",
    )
    st.download_button(
        label="Download Future Forecast (CSV)",
        data=display_fc.to_csv(index=False),
        file_name=f"task5_{selected_target.lower().replace(' ', '_')}_forecast_{forecast_horizon}m.csv",
        mime="text/csv",
        key="download_forecast_csv",
    )

with tab_history:
    st.subheader("Step 2: Historical Release Pattern Analysis (2008–2021)")
    ann_df = pd.DataFrame(trends["annual_trends"])
    seas_df = pd.DataFrame(trends["seasonality_profile"])
    fresh_df = pd.DataFrame(trends["freshness_trends"])
    genre_df = pd.DataFrame(trends["genre_trends"])

    h1, h2 = st.columns(2, gap="large")
    with h1:
        st.markdown("**Annual Catalog Additions: Movie vs TV Show**")
        ann_long = ann_df.melt(
            id_vars=["year", "total", "tv_share_pct"],
            value_vars=["movie", "tv_show"],
            var_name="Type",
            value_name="Titles",
        )
        ann_long["Type"] = ann_long["Type"].replace({"movie": "Movie", "tv_show": "TV Show"})
        ann_chart = (
            alt.Chart(ann_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("year:O", title="Year Added"),
                y=alt.Y("Titles:Q", title="Titles Added"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=["Movie", "TV Show"], range=["#E50914", "#2563EB"]),
                ),
                tooltip=["year:O", "Type:N", "Titles:Q", alt.Tooltip("tv_share_pct:Q", title="TV Share %")],
            )
            .properties(height=310)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            ann_chart,
            width="stretch",
            alt="Annual Netflix additions from 2008 to 2021 peaking in 2019 with rising TV Show share",
        )

    with h2:
        st.markdown("**Calendar Month Seasonality (2015–2021 Average)**")
        seas_long = seas_df.melt(
            id_vars=["month_num", "month_name", "seasonal_index"],
            value_vars=["avg_movie", "avg_tv_show"],
            var_name="Type",
            value_name="Avg Titles",
        )
        seas_long["Type"] = seas_long["Type"].replace(
            {"avg_movie": "Movie", "avg_tv_show": "TV Show"}
        )
        seas_chart = (
            alt.Chart(seas_long)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("month_name:N", sort=seas_df["month_name"].tolist(), title="Calendar Month"),
                y=alt.Y("Avg Titles:Q", title="Avg Titles Added / Month"),
                color=alt.Color(
                    "Type:N",
                    scale=alt.Scale(domain=["Movie", "TV Show"], range=["#E50914", "#2563EB"]),
                ),
                tooltip=[
                    alt.Tooltip("month_name:N", title="Month"),
                    "Type:N",
                    alt.Tooltip("Avg Titles:Q", format=".1f"),
                    alt.Tooltip("seasonal_index:Q", title="Seasonal Index", format=".3f"),
                ],
            )
            .properties(height=310)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            seas_chart,
            width="stretch",
            alt="Average Netflix monthly additions by calendar month showing July and Q4 surges",
        )

    h3, h4 = st.columns(2, gap="large")
    with h3:
        st.markdown("**Top 6 Genre Trajectories (2015–2021)**")
        genre_chart = (
            alt.Chart(genre_df)
            .mark_line(point=True, strokeWidth=2.3)
            .encode(
                x=alt.X("year:O", title="Year Added"),
                y=alt.Y("count:Q", title="Titles Added"),
                color=alt.Color("genre:N", title="Genre"),
                tooltip=["year:O", "genre:N", "count:Q"],
            )
            .properties(height=300)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            genre_chart,
            width="stretch",
            alt="Top 6 Netflix genre trajectories from 2015 to 2021 led by International Movies and Dramas",
        )

    with h4:
        st.markdown("**Catalog Freshness: Fresh Releases (<=1 Yr Lag) vs Mean Lag**")
        fresh_chart = (
            alt.Chart(fresh_df)
            .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.6, color="#10B981")
            .encode(
                x=alt.X("year:O", title="Year Added"),
                y=alt.Y("fresh_within_1yr_pct:Q", title="Titles Added Within 1 Year of Release (%)"),
                tooltip=[
                    "year:O",
                    alt.Tooltip("fresh_within_1yr_pct:Q", title="Fresh <=1 Yr (%)", format=".1f"),
                    alt.Tooltip("mean_lag_years:Q", title="Mean Lag (Yrs)", format=".2f"),
                    "titles:Q",
                ],
            )
            .properties(height=300)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        )
        st.altair_chart(
            fresh_chart,
            width="stretch",
            alt="Share of newly added Netflix titles released within one year from 2015 to 2021",
        )

    st.divider()
    st.subheader("Saved Historical Trend Report Plot")
    hist_png = REPORTS_DIR / "historical_trends.png"
    if hist_png.exists():
        st.image(
            str(hist_png),
            caption="Annual Additions, TV Show Share Growth & Calendar Month Seasonality",
            width="stretch",
            alt="Annual Netflix additions from 2008 to 2021 and monthly seasonality averages",
        )

with tab_eval:
    st.html(
        f'<div class="eval-kpi-grid">'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Winning Model ({html.escape(selected_target)})</div>'
        f'<div class="eval-kpi-val" style="font-size:1.18rem;">{html.escape(target_best_model)}</div>'
        f'<div class="eval-kpi-note">Lowest 12M recursive holdout RMSE</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Holdout MAE / RMSE</div>'
        f'<div class="eval-kpi-val">{target_best_metrics["mae"]:.2f} / {target_best_metrics["rmse"]:.2f}</div>'
        f'<div class="eval-kpi-note">Titles per month on 2020-10 &rarr; 2021-09</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">Holdout MAPE / sMAPE</div>'
        f'<div class="eval-kpi-val">{target_best_metrics["mape_pct"]:.1f}% / {target_best_metrics["smape_pct"]:.1f}%</div>'
        f'<div class="eval-kpi-note">Symmetric percentage accuracy</div></div>'
        f'<div class="eval-kpi"><div class="eval-kpi-label">MASE vs Seasonal Naive</div>'
        f'<div class="eval-kpi-val">{target_best_metrics["mase"]:.3f}</div>'
        f'<div class="eval-kpi-note">Values &lt; 1.0 beat seasonal naive baseline</div></div>'
        f'</div>'
    )

    st.subheader(f"12-Month Chronological Backtest: {selected_target} (2020-10 to 2021-09)")
    bt = report["backtest_by_target"][selected_target]
    bt_rows = [
        {"Month": dt_str, "Model": "Actual", "Titles": val}
        for dt_str, val in zip(bt["dates"], bt["actual"])
    ]
    for m_name, preds in bt["predictions"].items():
        for dt_str, p_val in zip(bt["dates"], preds):
            bt_rows.append({"Month": dt_str, "Model": m_name, "Titles": p_val})
    bt_df = pd.DataFrame(bt_rows)

    domain_models = ["Actual"] + model_names
    range_colors = ["#0F172A" if not is_dark else "#F8FAFC"] + [
        MODEL_COLORS.get(m, "#64748B") for m in model_names
    ]

    bt_chart = (
        alt.Chart(bt_df)
        .mark_line(point=True, strokeWidth=2.3)
        .encode(
            x=alt.X("Month:N", title="Holdout Month"),
            y=alt.Y("Titles:Q", title="Monthly Titles Added"),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=domain_models, range=range_colors),
            ),
            tooltip=["Month:N", "Model:N", alt.Tooltip("Titles:Q", format=".1f")],
        )
        .properties(height=360)
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        .configure_legend(labelColor=chart_text, titleColor=chart_text)
    )
    st.altair_chart(
        bt_chart,
        width="stretch",
        alt=f"12-month chronological backtest comparing actual {selected_target} additions against 5 forecasting models",
    )

    st.subheader(f"Model Benchmark Comparison ({selected_target})")
    lb_df = pd.DataFrame(target_leaderboard)
    rmse_chart = (
        alt.Chart(lb_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("model_name:N", sort="x", title=""),
            x=alt.X("rmse:Q", title="Holdout RMSE (Lower is Better)"),
            color=alt.Color(
                "model_name:N",
                legend=None,
                scale=alt.Scale(
                    domain=model_names,
                    range=[MODEL_COLORS.get(m, "#64748B") for m in model_names],
                ),
            ),
            tooltip=["model_name", "mae", "rmse", "mape_pct", "smape_pct", "mase", "cv_rmse"],
        )
        .properties(height=230)
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
    )
    st.altair_chart(
        rmse_chart,
        width="stretch",
        alt=f"Holdout RMSE benchmark across 5 forecasting models for {selected_target}",
    )
    st.dataframe(
        lb_df,
        width="stretch",
        hide_index=True,
        alt=f"Evaluation metrics table for all 5 forecasting models on {selected_target}",
    )

    st.divider()
    st.subheader("Saved Evaluation Plots")
    p1, p2 = st.columns(2, gap="medium")
    with p1:
        comp_png = REPORTS_DIR / "model_comparison.png"
        if comp_png.exists():
            st.image(
                str(comp_png),
                caption="12-Month Chronological Model Benchmark & Backtest",
                width="stretch",
                alt="Holdout RMSE comparison and actual versus predicted backtest trajectories",
            )
    with p2:
        fc_png = REPORTS_DIR / "forecast_horizon.png"
        if fc_png.exists():
            st.image(
                str(fc_png),
                caption="12-Month Future Forecast & Movie/TV Show Split",
                width="stretch",
                alt="12-month future forecast with 80% and 95% confidence bands and Movie versus TV Show split",
            )

    st.download_button(
        label="Download Full Evaluation Report (JSON)",
        data=json.dumps(report, indent=2),
        file_name="task5_evaluation_report.json",
        mime="application/json",
        key="download_eval_json",
    )

with tab_features:
    st.html(
        '<div class="info-banner">'
        '<strong>Leak-Free Time-Based Feature Engineering:</strong> Monthly additions from '
        f'<code>{mod_window["start"][:7]}</code> to <code>{mod_window["end"][:7]}</code> '
        f'(<strong>{mod_window["total_months"]}</strong> continuous months, 0 gaps) are transformed into '
        f'<strong>{summary["time_feature_count"]}</strong> temporal features: trend indices '
        '(<code>time_idx</code>, <code>time_idx_log</code>), Fourier seasonal harmonics '
        '(<code>month_sin</code>, <code>month_cos</code>, <code>quarter_sin</code>, <code>quarter_cos</code>), '
        'autoregressive lags (<code>lag_1..12</code>), rolling statistics, EWMA momentum, and YoY diffs. '
        'Identifier <code>show_id</code> is excluded and multi-step forecasts feed predictions recursively.'
        '</div>'
    )

    st.subheader(f"Additive Time-Series Decomposition ({selected_target})")
    decomp_df = compute_additive_decomposition(forecaster.series_map[selected_target])
    d1, d2 = st.columns(2, gap="large")
    with d1:
        obs_trend_long = decomp_df.melt(
            id_vars=["date", "year_month"],
            value_vars=["observed", "trend"],
            var_name="Component",
            value_name="Value",
        )
        obs_trend_chart = (
            alt.Chart(obs_trend_long)
            .mark_line(strokeWidth=2.3)
            .encode(
                x=alt.X("date:T", title="Month"),
                y=alt.Y("Value:Q", title="Titles Added"),
                color=alt.Color(
                    "Component:N",
                    scale=alt.Scale(domain=["observed", "trend"], range=["#64748B", "#E50914"]),
                ),
                tooltip=["year_month:N", "Component:N", alt.Tooltip("Value:Q", format=".1f")],
            )
            .properties(height=270)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
            .configure_legend(labelColor=chart_text, titleColor=chart_text)
        )
        st.altair_chart(
            obs_trend_chart,
            width="stretch",
            alt=f"Observed monthly series and 12-month centered trend for {selected_target}",
        )

    with d2:
        seas_comp_chart = (
            alt.Chart(decomp_df)
            .mark_line(strokeWidth=2.2, color="#2563EB")
            .encode(
                x=alt.X("date:T", title="Month"),
                y=alt.Y("seasonal:Q", title="Seasonal Effect (+/- Titles)"),
                tooltip=["year_month:N", alt.Tooltip("seasonal:Q", format="+.1f")],
            )
            .properties(height=270)
            .configure(background="transparent")
            .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
        )
        st.altair_chart(
            seas_comp_chart,
            width="stretch",
            alt=f"Extracted monthly seasonal cycle for {selected_target}",
        )

    st.subheader(f"Time-Based Feature Importance ({selected_target})")
    imp_df = forecaster.get_feature_importance(selected_target)
    imp_chart = (
        alt.Chart(imp_df.head(14))
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#E50914")
        .encode(
            y=alt.Y("display_name:N", sort="-x", title="Engineered Time Feature"),
            x=alt.X("mean_importance:Q", title="Mean Importance (Random Forest + Gradient Boosting)"),
            tooltip=[
                "feature:N",
                "display_name:N",
                alt.Tooltip("mean_importance:Q", format=".4f"),
                alt.Tooltip("rf_importance:Q", format=".4f"),
                alt.Tooltip("gbr_importance:Q", format=".4f"),
            ],
        )
        .properties(height=360)
        .configure(background="transparent")
        .configure_axis(labelColor=chart_text, titleColor=chart_text, gridColor=grid_col)
    )
    st.altair_chart(
        imp_chart,
        width="stretch",
        alt=f"Top engineered time-based feature importances for {selected_target}",
    )

    with st.expander("Preview Supervised Time-Series Feature Matrix (Last 18 Months)", expanded=False):
        X_sup, y_sup, dates_sup = build_supervised_frame(forecaster.series_map[selected_target])
        sup_preview = X_sup.copy()
        sup_preview.insert(0, "year_month", dates_sup.strftime("%Y-%m"))
        sup_preview["target_titles"] = y_sup
        st.dataframe(
            sup_preview.tail(18),
            width="stretch",
            hide_index=True,
            alt=f"Supervised time-series feature matrix preview for {selected_target}",
        )

    decomp_png = REPORTS_DIR / "seasonality_decomposition.png"
    if decomp_png.exists():
        st.image(
            str(decomp_png),
            caption="Time-Series Decomposition & Engineered Feature Importances",
            width="stretch",
            alt="Observed series, 12-month trend, seasonal cycle, residuals, and top time feature importances",
        )
