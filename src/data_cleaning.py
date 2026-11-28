"""
data_cleaning.py
Step 2: Clean the raw daily rainfall CSV and save a tidy version.

What this script does:
  1. Loads the raw CSV from data/raw/
  2. Keeps only the columns we need and gives them short names
  3. Converts the date text into real dates
  4. Fixes inconsistent district / station spelling (e.g. KAMRUP vs Kamrup)
  5. Removes invalid rows (bad dates, missing or negative rainfall, duplicates)
  6. Saves the result to data/processed/rainfall_daily_clean.csv
  7. Prints a quality report so you can see exactly what was changed

The raw file is never modified.

Run from the project's main folder:
    python src/data_cleaning.py
"""

from pathlib import Path
import pandas as pd

# ---- CHANGE THIS if your file has a different name ----
CSV_FILE_NAME = "rainfall_manual_daily_assam_as_2021_2025.csv"

PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_DIR / "data" / "raw" / CSV_FILE_NAME
OUT_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_daily_clean.csv"

# Original column name -> short name we will use in the project
COLUMN_MAP = {
    "Station": "station",
    "District": "district",
    "Tehsil": "tehsil",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Data Acquisition Time": "date",
    "Manual Daily Rainfall (mm)": "rainfall_mm",
}

DATE_FORMAT = "%d-%m-%Y %H:%M"   # example: 09-03-2021 08:30
EXTREME_MM = 300                 # we only REPORT values above this; we do not delete them


def load_raw(path):
    """Read the raw CSV and check that the columns we need exist."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\n"
            "Put your CSV in data/raw/ and check CSV_FILE_NAME in this script."
        )
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file is empty.")
    except pd.errors.ParserError as error:
        raise ValueError(f"The CSV file could not be parsed: {error}")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    missing = [col for col in COLUMN_MAP if col not in df.columns]
    if missing:
        raise ValueError(
            f"These expected columns are missing from the CSV: {missing}\n"
            f"Columns found: {list(df.columns)}"
        )
    return df


def clean(df):
    """Clean the data. Returns the clean DataFrame and a dictionary of counts."""
    report = {"rows_in_raw_file": len(df)}

    # 1. Keep only needed columns and rename them
    df = df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP).copy()

    # 2. Convert date text to real dates. Bad dates become NaT (not-a-time)
    df["date"] = pd.to_datetime(df["date"], format=DATE_FORMAT, errors="coerce")
    report["bad_dates_removed"] = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])
    # The time is always 08:30, so keep only the calendar date
    df["date"] = df["date"].dt.normalize()

    # 3. Rainfall must be a number and cannot be negative
    df["rainfall_mm"] = pd.to_numeric(df["rainfall_mm"], errors="coerce")
    report["missing_rainfall_removed"] = int(df["rainfall_mm"].isna().sum())
    df = df.dropna(subset=["rainfall_mm"])
    report["negative_rainfall_removed"] = int((df["rainfall_mm"] < 0).sum())
    df = df[df["rainfall_mm"] >= 0]

    # 4. Tidy text: remove extra spaces, make capitalisation consistent
    for col in ["station", "district", "tehsil"]:
        df[col] = (
            df[col].astype(str)
            .str.replace(r"\s+", " ", regex=True)   # "Barpeta  E & D" -> "Barpeta E & D"
            .str.strip()
        )
    df["district"] = df["district"].str.title()      # KAMRUP -> Kamrup
    df["tehsil"] = df["tehsil"].str.title()

    # 5. Remove duplicate readings (same station on the same day)
    report["duplicates_removed"] = int(df.duplicated(["station", "date"]).sum())
    df = df.drop_duplicates(["station", "date"], keep="first")

    # 6. Sort by time (important for time-series work later)
    df = df.sort_values(["date", "station"]).reset_index(drop=True)

    report["rows_in_clean_file"] = len(df)
    return df, report


def print_report(df, report):
    """Print what happened, so nothing is hidden from you."""
    print("=" * 60)
    print("CLEANING REPORT")
    for key, value in report.items():
        print(f"  {key}: {value}")

    print("\nDate range:", df["date"].min().date(), "to", df["date"].max().date())
    print("Stations:", df["station"].nunique())
    print("Districts:", df["district"].nunique())
    print("Smallest daily value (mm):", df["rainfall_mm"].min())
    print("Largest daily value (mm): ", df["rainfall_mm"].max())
    print("Rows with exactly 0 mm:   ", int((df["rainfall_mm"] == 0).sum()))

    extreme = df[df["rainfall_mm"] > EXTREME_MM]
    if not extreme.empty:
        print(f"\nValues above {EXTREME_MM} mm in one day (kept, but please verify):")
        print(extreme[["station", "district", "date", "rainfall_mm"]].to_string(index=False))

    print("\nReadings per district:")
    print(df["district"].value_counts().to_string())

    print("\nNumber of readings in each month (shows data gaps):")
    counts = df.groupby([df["date"].dt.year.rename("year"),
                         df["date"].dt.month.rename("month")]).size()
    print(counts.unstack(fill_value=0).to_string())


def main():
    try:
        raw = load_raw(RAW_PATH)
        clean_df, report = clean(raw)
        if clean_df.empty:
            raise ValueError("No valid rows are left after cleaning.")
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(OUT_PATH, index=False)
        print_report(clean_df, report)
        print(f"\nSaved clean data to: {OUT_PATH}")
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()