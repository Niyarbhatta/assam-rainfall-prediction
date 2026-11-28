"""
predict.py
Step 5: Predict rainfall for the month AFTER the last month in the data.

What this script does:
  1. Loads the monthly rainfall file
  2. Trains each method on ALL available months
     (in Step 4 we held back 6 months only to test fairly; now we use everything)
  3. Predicts the next month with every method
  4. Marks which method scored best on the Step 4 test (read from outputs/model_results.csv)
  5. Saves the predictions to outputs/next_month_prediction.csv

IMPORTANT: "next month" means the month after the data ends. It is NOT
necessarily next month from today's date.

Run from the project's main folder (run train_models.py first):
    python src/predict.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_next_month_features,
    build_training_table,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_state.csv"
RESULTS_PATH = PROJECT_DIR / "outputs" / "model_results.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs" / "next_month_prediction.csv"

RANDOM_STATE = 42
MIN_TRAIN_ROWS = 12


def load_monthly(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\nRun 'python src/monthly_data.py' first."
        )
    df = pd.read_csv(path, parse_dates=["month"])
    if df.empty:
        raise ValueError("The monthly file has no rows.")
    return df


def predict_next_month(series):
    """
    Train every method on all months in 'series' and predict the next month.

    'series' is a table with the columns 'month' and 'rainfall_mm'.
    Returns (dictionary of method name -> predicted mm, next month as a date).
    The dashboard (Step 6) uses this same function.
    """
    table = build_training_table(series)
    if len(table) < MIN_TRAIN_ROWS:
        raise ValueError(
            f"Only {len(table)} usable months. Need at least {MIN_TRAIN_ROWS} to train."
        )
    next_features, next_month = build_next_month_features(series)

    predictions = {}

    # Baseline 1: last month's rainfall
    predictions["Baseline: last month"] = float(next_features["lag_1"].iloc[0])

    # Baseline 2: average of the same calendar month in the data
    month_average = table.groupby("month_number")[TARGET_COLUMN].mean()
    same_month = month_average.get(next_month.month, table[TARGET_COLUMN].mean())
    predictions["Baseline: calendar-month average"] = float(same_month)

    # Linear Regression
    linear = LinearRegression()
    linear.fit(table[FEATURE_COLUMNS], table[TARGET_COLUMN])
    predictions["Linear Regression"] = float(linear.predict(next_features)[0])

    # Random Forest
    forest = RandomForestRegressor(
        n_estimators=200, max_depth=3, min_samples_leaf=2, random_state=RANDOM_STATE
    )
    forest.fit(table[FEATURE_COLUMNS], table[TARGET_COLUMN])
    predictions["Random Forest"] = float(forest.predict(next_features)[0])

    # Rainfall cannot be negative
    predictions = {name: max(0.0, value) for name, value in predictions.items()}
    return predictions, next_month


def best_method_from_step4(path):
    """Read the Step 4 results and return the method with the smallest RMSE (or None)."""
    if not path.exists():
        return None
    try:
        results = pd.read_csv(path)
        return results.sort_values("RMSE_mm").iloc[0]["method"]
    except (KeyError, IndexError, pd.errors.ParserError):
        return None


def main():
    try:
        state = load_monthly(STATE_PATH)
        series = state[["month", "rainfall_mm"]]
        last_month = pd.to_datetime(series["month"]).max()

        predictions, next_month = predict_next_month(series)
        best = best_method_from_step4(RESULTS_PATH)

        print("=" * 60)
        print(f"Data ends in:        {last_month:%B %Y}")
        print(f"Predicting rainfall: {next_month:%B %Y}")
        print("(average rainfall per station, in mm)\n")

        rows = []
        for name, value in predictions.items():
            rows.append({
                "method": name,
                "predicted_mm": round(value, 1),
                "best_on_step4_test": "yes" if name == best else "",
            })
        table = pd.DataFrame(rows)
        print(table.to_string(index=False))

        if best is None:
            print("\n(Run 'python src/train_models.py' to see which method scored best.)")
        else:
            print(f"\nBest on the Step 4 test months (lowest RMSE): {best}")

        table.insert(0, "predicted_month", f"{next_month:%Y-%m}")
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(OUTPUT_PATH, index=False)
        print(f"\nSaved: {OUTPUT_PATH}")

        print("\nREMINDERS:")
        print("- These are estimates, not guarantees. Rainfall is hard to predict.")
        print("- The models learned from only about 3 years of data.")
        print("- This project predicts monthly rainfall only. It does NOT predict floods.")
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()