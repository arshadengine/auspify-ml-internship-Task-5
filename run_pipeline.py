"""CLI entrypoint to run Task 5 time-series forecasting, evaluation, and save artifacts."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.forecasting import run_pipeline

if __name__ == "__main__":
    report = run_pipeline(verbose=True)
    print("=== Task 5 Complete ===")
    print("Best Model By Target:")
    print(json.dumps(report["best_model_by_target"], indent=2))
    print("\nAll Content Holdout Leaderboard (12-Month Recursive Forecast):")
    for row in report["leaderboard_by_target"]["All Content"]:
        print(
            f"  {row['model_name']:22s} | MAE={row['mae']:5.2f} | "
            f"RMSE={row['rmse']:5.2f} | MAPE={row['mape_pct']:5.2f}% | "
            f"MASE={row['mase']:6.3f} | CV_RMSE={row['cv_rmse']:5.2f}"
        )
    print("\nNext 6 Months Projected Additions (All Content):")
    for row in report["future_forecasts"]["All Content"][:6]:
        print(
            f"  {row['year_month']}: {row['predicted_titles']:6.1f} titles "
            f"[80%: {row['lower_80']:.0f}-{row['upper_80']:.0f}]"
        )
