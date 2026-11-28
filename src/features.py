"""
features.py
Step 4a: Build the input columns ("features") that the ML models learn from.

A model needs numbers to learn from. For each month we create:

  lag_1       rainfall of the previous month
  lag_2       rainfall of the month before that
  month_sin   }  the calendar month turned into a circle, so that
  month_cos   }  December (12) and January (1) are treated as neighbours

The thing we want to predict (the "target") is that month's rainfall.

IMPORTANT: a month's features only use rainfall from EARLIER months,
so the model never sees the answer it is trying to predict.

This file is not run directly. train_models.py (Step 4) and predict.py (Step 5)
import it, so both use exactly the same features.
"""

import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["lag_1", "lag_2", "month_sin", "month_cos"]
TARGET_COLUMN = "rainfall_mm"


def _add_month_circle(df, month_number_column):
    """Add month_sin and month_cos columns from a month number (1-12)."""
    angle = 2 * np.pi * (df[month_number_column] - 1) / 12
    df["month_sin"] = np.sin(angle)
    df["month_cos"] = np.cos(angle)
    return df


def make_monthly_series(state):
    """
    Return a table with exactly one row for every month between the first and
    last month, in time order. A month with no data stays as NaN (empty).
    """
    if "month" not in state.columns or TARGET_COLUMN not in state.columns:
        raise ValueError("The monthly file needs 'month' and 'rainfall_mm' columns.")
    series = state[["month", TARGET_COLUMN]].copy()
    series["month"] = pd.to_datetime(series["month"])
    series = series.sort_values("month").set_index("month")
    full_range = pd.date_range(series.index.min(), series.index.max(), freq="MS")
    series = series.reindex(full_range)
    series.index.name = "month"
    return series.reset_index()


def build_training_table(state):
    """
    Build the table used for training and testing.
    One row per month. Rows that do not have two earlier months are dropped.
    """
    df = make_monthly_series(state)
    df["lag_1"] = df[TARGET_COLUMN].shift(1)
    df["lag_2"] = df[TARGET_COLUMN].shift(2)
    df["month_number"] = df["month"].dt.month
    df = _add_month_circle(df, "month_number")
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).reset_index(drop=True)
    if df.empty:
        raise ValueError("Not enough monthly data to build features.")
    return df


def build_next_month_features(state):
    """
    Build ONE row of features for the month after the last month in the data.
    Used in Step 5 to predict next month's rainfall.
    Returns (feature_row_as_DataFrame, next_month_timestamp).
    """
    df = make_monthly_series(state)
    if len(df) < 2:
        raise ValueError("Need at least 2 months of data to predict.")
    last_two = df[TARGET_COLUMN].iloc[-2:]
    if last_two.isna().any():
        raise ValueError("The last two months must have data to make a prediction.")

    next_month = df["month"].iloc[-1] + pd.offsets.MonthBegin(1)
    row = pd.DataFrame({
        "lag_1": [df[TARGET_COLUMN].iloc[-1]],
        "lag_2": [df[TARGET_COLUMN].iloc[-2]],
        "month_number": [next_month.month],
    })
    row = _add_month_circle(row, "month_number")
    return row[FEATURE_COLUMNS], next_month