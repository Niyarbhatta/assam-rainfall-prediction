"""
monthly_data.py
Step 3a: Turn the cleaned DAILY readings into MONTHLY rainfall.

How the monthly number is calculated (please read, this is important):

  monthly rainfall (mm) = total rainfall recorded in that month
                          / number of ACTIVE stations in that month

  A station is "active" from its first reading to its last reading in the data.

  ASSUMPTION: the file has no 0 mm days, so a day with no reading by an
  active station is treated as a dry day (0 mm). We cannot prove this from
  the file. If those days were really "not reported", the monthly values
  are slightly too low. This is a limitation to mention in your README.

Other rules:
  - The last month is dropped if the data stops before the end of that month
    (a partial month would look artificially dry).
  - Months at the END of the data are dropped if fewer than MIN_ACTIVE_STATIONS
    stations are active. An average from 3 stations is not comparable with
    an average from 38 stations.
  - A month with no readings at all is "no data", not "0 mm".

Outputs (in data/processed/):
  rainfall_monthly_state.csv     one row per month for all of Assam (stations in this file)
  rainfall_monthly_district.csv  one row per district per month

Run from the project's main folder:
    python src/monthly_data.py
"""

from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_daily_clean.csv"
OUT_STATE = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_state.csv"
OUT_DISTRICT = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_district.csv"

REQUIRED_COLUMNS = ["station", "district", "date", "rainfall_mm"]

# Trailing months with fewer active stations than this are dropped
MIN_ACTIVE_STATIONS = 10


def load_clean_daily(path):
    """Load the cleaned daily file made by data_cleaning.py."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\nRun 'python src/data_cleaning.py' first."
        )
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in cleaned file: {missing}")
    if df.empty:
        raise ValueError("The cleaned file has no rows.")
    return df


def find_last_usable_month(df):
    """Return the last month that is fully covered by the data."""
    last_date = df["date"].max()
    last_month = last_date.to_period("M")
    if last_date.date() < last_month.end_time.date():
        last_month = last_month - 1      # last month is incomplete, drop it
    return last_month


def build_station_windows(df):
    """For each station, find the first and last month it reported."""
    windows = df.groupby("station").agg(
        district=("district", "first"),
        first_month=("month", "min"),
        last_month=("month", "max"),
    )
    return windows.reset_index()


def monthly_table(df, windows, all_months):
    """
    Build one row per month:
    total rainfall, number of readings, active stations, and the average.
    """
    totals = df.groupby("month")["rainfall_mm"].sum()
    readings = df.groupby("month")["rainfall_mm"].size()

    rows = []
    for month in all_months:
        active = int(((windows["first_month"] <= month) & (windows["last_month"] >= month)).sum())
        total = float(totals.get(month, 0.0))
        n_read = int(readings.get(month, 0))
        rows.append({
            "month": month,
            "total_recorded_mm": total,
            "n_readings": n_read,
            "n_active_stations": active,
            "rainfall_mm": total / active if active > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def build_monthly(df):
    """Create the state-level and district-level monthly tables."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")

    # Drop an incomplete final month
    last_ok = find_last_usable_month(df)
    df = df[df["month"] <= last_ok]

    first_month = df["month"].min()
    all_months = pd.period_range(first_month, df["month"].max(), freq="M")
    windows = build_station_windows(df)

    # Drop trailing months where too few stations are still reporting
    for month in reversed(list(all_months)):
        active = int(((windows["first_month"] <= month) & (windows["last_month"] >= month)).sum())
        if active >= MIN_ACTIVE_STATIONS:
            break
        all_months = all_months[all_months < month]
    if len(all_months) == 0:
        raise ValueError("No month has enough active stations. Check the data.")
    df = df[df["month"] <= all_months.max()]
    # (windows are NOT rebuilt here, so a station keeps its true first/last month)

    # ---- State level ----
    state = monthly_table(df, windows, all_months)
    # Months with zero readings anywhere = "no data", not "0 mm"
    state.loc[state["n_readings"] == 0, "rainfall_mm"] = float("nan")

    # ---- District level ----
    district_parts = []
    for name, win_d in windows.groupby("district"):
        df_d = df[df["district"] == name]
        part = monthly_table(df_d, win_d, all_months)
        part.insert(0, "district", name)
        district_parts.append(part)
    district = pd.concat(district_parts, ignore_index=True)

    # Convert Period to a normal date (first day of month) for easy saving/plotting
    for table in (state, district):
        table["month"] = table["month"].dt.to_timestamp()
        table["year"] = table["month"].dt.year
        table["month_number"] = table["month"].dt.month

    return state, district


def main():
    try:
        daily = load_clean_daily(IN_PATH)
        state, district = build_monthly(daily)

        state.to_csv(OUT_STATE, index=False)
        district.to_csv(OUT_DISTRICT, index=False)

        print("=" * 60)
        print("MONTHLY DATA (all stations in the file)")
        print(f"Months covered: {state['month'].min().date()} to {state['month'].max().date()}")
        print(f"Number of months: {len(state)}")
        missing = state[state['rainfall_mm'].isna()]
        print(f"Months with NO data at all: {len(missing)}")
        if len(missing) > 0:
            print(missing[["month"]].to_string(index=False))
        print()
        show = state[["month", "n_readings", "n_active_stations", "rainfall_mm"]].copy()
        show["month"] = show["month"].dt.strftime("%Y-%m")
        show["rainfall_mm"] = show["rainfall_mm"].round(1)
        print(show.to_string(index=False))
        print(f"\nSaved: {OUT_STATE}")
        print(f"Saved: {OUT_DISTRICT}")
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()