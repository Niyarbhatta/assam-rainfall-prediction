"""
train_models.py
Step 4b: Compare simple baselines with Linear Regression and Random Forest.

What this script does:
  1. Loads the monthly rainfall file (made in Step 3)
  2. Builds features (features.py)
  3. Splits the data BY TIME: older months for training, newest months for testing
     (we never shuffle time-series data, or the model would "peek" into the future)
  4. Trains the models on the training months only
  5. Predicts the test months and scores each method with MAE and RMSE
  6. Saves the scores, the predictions and a graph in outputs/

Methods compared:
  Baseline 1  "Last month"            predict this month = last month's rainfall
  Baseline 2  "Calendar-month average" predict = average of the same month
                                        in the training years
  Linear Regression
  Random Forest

Scores (smaller is better, both in mm):
  MAE   average size of the error
  RMSE  like MAE but punishes big mistakes more

Run from the project's main folder (run monthly_data.py first):
    python src/train_models.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

from features import FEATURE_COLUMNS, TARGET_COLUMN, build_training_table

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_state.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TEST_MONTHS = 6          # the newest 6 months are kept for testing
MIN_TRAIN_ROWS = 12      # refuse to train on less than this
RANDOM_STATE = 42        # makes Random Forest give the same answer every run


def load_monthly(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\nRun 'python src/monthly_data.py' first."
        )
    df = pd.read_csv(path, parse_dates=["month"])
    if df.empty:
        raise ValueError("The monthly file has no rows.")
    return df


def split_by_time(table):
    """Older rows = train, newest rows = test. No shuffling."""
    table = table.sort_values("month").reset_index(drop=True)
    n_train = len(table) - TEST_MONTHS
    if n_train < MIN_TRAIN_ROWS:
        raise ValueError(
            f"Only {n_train} training months would be left. "
            f"Need at least {MIN_TRAIN_ROWS}. Use a longer dataset or lower TEST_MONTHS."
        )
    return table.iloc[:n_train].copy(), table.iloc[n_train:].copy()


def score(actual, predicted):
    """Return MAE and RMSE."""
    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    return mae, rmse


def make_predictions(train, test):
    """Return a dictionary: method name -> predictions for the test months."""
    predictions = {}

    # Baseline 1: last month's rainfall
    predictions["Baseline: last month"] = test["lag_1"].values

    # Baseline 2: average of the same calendar month in the TRAINING years only
    month_average = train.groupby("month_number")[TARGET_COLUMN].mean()
    overall_average = train[TARGET_COLUMN].mean()
    predictions["Baseline: calendar-month average"] = (
        test["month_number"].map(month_average).fillna(overall_average).values
    )

    # Linear Regression
    linear = LinearRegression()
    linear.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    predictions["Linear Regression"] = linear.predict(test[FEATURE_COLUMNS])

    # Random Forest (kept small, because we have very little data)
    forest = RandomForestRegressor(
        n_estimators=200, max_depth=3, min_samples_leaf=2, random_state=RANDOM_STATE
    )
    forest.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
    predictions["Random Forest"] = forest.predict(test[FEATURE_COLUMNS])

    # Rainfall cannot be negative
    return {name: np.clip(values, 0, None) for name, values in predictions.items()}


def plot_predictions(test, predictions):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(test["month"], test[TARGET_COLUMN], marker="o", linewidth=3,
            color="black", label="Actual")
    for name, values in predictions.items():
        ax.plot(test["month"], values, marker="x", linestyle="--", label=name)
    ax.set_title("Test months: actual vs predicted rainfall")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "actual_vs_predicted_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved graph: {path}")


def main():
    try:
        state = load_monthly(STATE_PATH)
        table = build_training_table(state)
        train, test = split_by_time(table)

        print("=" * 60)
        print(f"Rows usable for ML: {len(table)}")
        print(f"Training: {len(train)} months "
              f"({train['month'].min():%Y-%m} to {train['month'].max():%Y-%m})")
        print(f"Testing:  {len(test)} months "
              f"({test['month'].min():%Y-%m} to {test['month'].max():%Y-%m})")

        predictions = make_predictions(train, test)

        rows = []
        for name, values in predictions.items():
            mae, rmse = score(test[TARGET_COLUMN], values)
            rows.append({"method": name, "MAE_mm": round(mae, 1), "RMSE_mm": round(rmse, 1)})
        results = pd.DataFrame(rows).sort_values("RMSE_mm").reset_index(drop=True)

        print("\nRESULTS ON THE TEST MONTHS (smaller is better):")
        print(results.to_string(index=False))

        # Show the actual numbers behind the scores
        detail = pd.DataFrame({"month": test["month"].dt.strftime("%Y-%m").values,
                               "actual_mm": test[TARGET_COLUMN].round(1).values})
        for name, values in predictions.items():
            detail[name] = np.round(values, 1)
        print("\nACTUAL vs PREDICTED (mm):")
        print(detail.to_string(index=False))

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
        detail.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
        print(f"\nSaved: {OUTPUT_DIR / 'model_results.csv'}")
        print(f"Saved: {OUTPUT_DIR / 'test_predictions.csv'}")
        plot_predictions(test, predictions)

        print("\nREMINDER: the test set is small, so these scores are rough.")
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()