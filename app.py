"""
app.py
Step 6: Interactive Streamlit dashboard for Assam rainfall.

Run from the project's main folder:
    streamlit run app.py

The dashboard has four tabs:
  Overview            history of monthly rainfall and seasonal pattern
  Next-month forecast prediction for the month after the data ends
  Test results        actual vs predicted rainfall on held-out months
  About & limits      how the numbers are made and what they cannot do

It uses the files made in Steps 2 and 3, and the functions from Steps 4 and 5.
"""

import calendar
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR / "src"))   # so we can import our own files in src/

from features import build_training_table            # noqa: E402
from predict import predict_next_month               # noqa: E402
from train_models import make_predictions, score, split_by_time, TEST_MONTHS  # noqa: E402

STATE_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_state.csv"
DISTRICT_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_district.csv"
ALL_ASSAM = "All Assam (all stations in the dataset)"


# ----------------------------------------------------------------------------
# Loading data
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Load the monthly files made by monthly_data.py."""
    for path in (STATE_PATH, DISTRICT_PATH):
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find: {path.name}\n"
                "Run these first:  python src/data_cleaning.py  then  python src/monthly_data.py"
            )
    state = pd.read_csv(STATE_PATH, parse_dates=["month"])
    district = pd.read_csv(DISTRICT_PATH, parse_dates=["month"])
    if state.empty or district.empty:
        raise ValueError("A monthly file is empty. Re-run the earlier steps.")
    needed = {"month", "rainfall_mm", "n_active_stations"}
    for name, df in (("state", state), ("district", district)):
        missing = needed - set(df.columns)
        if missing:
            raise ValueError(f"The {name} monthly file is missing columns: {sorted(missing)}")
    return state, district


def get_series(region, state, district):
    """Return (monthly table with month + rainfall_mm, number of stations) for a region."""
    if region == ALL_ASSAM:
        data = state
    else:
        data = district[district["district"] == region]
    data = data[data["n_active_stations"] > 0]
    series = data[["month", "rainfall_mm"]].dropna().sort_values("month").reset_index(drop=True)
    n_stations = int(data["n_active_stations"].max()) if len(data) else 0
    return series, n_stations


# ----------------------------------------------------------------------------
# ML helpers (cached so the dashboard stays fast)
# ----------------------------------------------------------------------------
@st.cache_data
def forecast(series):
    """Predict the month after the data ends. Returns (predictions, month, error)."""
    try:
        predictions, next_month = predict_next_month(series)
        return predictions, next_month, None
    except ValueError as error:
        return None, None, str(error)


@st.cache_data
def backtest(series):
    """Train on older months, test on the newest months. Returns (test, predictions, results, error)."""
    try:
        table = build_training_table(series)
        train, test = split_by_time(table)
    except ValueError as error:
        return None, None, None, str(error)
    predictions = make_predictions(train, test)
    rows = []
    for name, values in predictions.items():
        mae, rmse = score(test["rainfall_mm"], values)
        rows.append({"Method": name, "MAE (mm)": round(mae, 1), "RMSE (mm)": round(rmse, 1)})
    results = pd.DataFrame(rows).sort_values("RMSE (mm)").reset_index(drop=True)
    return test, predictions, results, None


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def plot_timeline(series, region):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series["month"], series["rainfall_mm"], marker="o", color="tab:blue")
    ax.set_title(f"Monthly rainfall: {region}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_calendar_average(series):
    work = series.copy()
    work["month_number"] = work["month"].dt.month
    avg = work.groupby("month_number")["rainfall_mm"].mean().reindex(range(1, 13))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar([calendar.month_abbr[m] for m in avg.index], avg.values, color="tab:green")
    ax.set_title("Average rainfall by calendar month")
    ax.set_ylabel("Average rainfall (mm)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    years_per_month = work.groupby("month_number")["rainfall_mm"].count()
    return int(years_per_month.min()), int(years_per_month.max())


def plot_forecast(series, predictions, next_month, best):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(series["month"], series["rainfall_mm"], marker="o", color="black", label="Actual")
    markers = ["s", "D", "^", "v"]
    for marker, (name, value) in zip(markers, predictions.items()):
        label = f"{name} (best on test)" if name == best else name
        ax.scatter([next_month], [value], marker=marker, s=90, label=label, zorder=3)
    ax.set_title(f"Actual rainfall and predictions for {next_month:%B %Y}")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def plot_backtest(test, predictions):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(test["month"], test["rainfall_mm"], marker="o", linewidth=3, color="black", label="Actual")
    for name, values in predictions.items():
        ax.plot(test["month"], values, marker="x", linestyle="--", label=name)
    ax.set_title("Test months: actual vs predicted rainfall")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
def tab_overview(series, region):
    wettest = series.loc[series["rainfall_mm"].idxmax()]
    driest = series.loc[series["rainfall_mm"].idxmin()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Months of data", len(series))
    c2.metric("Wettest month", f"{wettest['month']:%b %Y}")
    c2.caption(f"{wettest['rainfall_mm']:.0f} mm of rainfall")
    c3.metric("Driest month", f"{driest['month']:%b %Y}")
    c3.caption(f"{driest['rainfall_mm']:.1f} mm of rainfall")
    st.caption(f"Data range: {series['month'].min():%B %Y} to {series['month'].max():%B %Y}")

    plot_timeline(series, region)
    low, high = plot_calendar_average(series)
    st.caption(
        f"Each bar uses only {low} to {high} years of data, so treat it as a rough pattern, "
        "not a reliable climate average."
    )
    with st.expander("Show the monthly numbers"):
        table = series.copy()
        table["month"] = table["month"].dt.strftime("%Y-%m")
        st.dataframe(table.rename(columns={"month": "Month", "rainfall_mm": "Rainfall (mm)"}),
                     hide_index=True)


def tab_forecast(series, region):
    predictions, next_month, error = forecast(series)
    if error:
        st.info(f"A prediction is not possible for this selection.\n\n{error}")
        return
    _, _, results, _ = backtest(series)
    best = results.iloc[0]["Method"] if results is not None else None

    last_month = series["month"].max()
    st.subheader(f"Predicted rainfall for {next_month:%B %Y}")
    st.caption(
        f"The data for {region} ends in {last_month:%B %Y}, so 'next month' means the month "
        "after that. It is not necessarily next month from today's date."
    )

    values = list(predictions.values())
    spread = max(values) - min(values)
    if best is not None:
        c1, c2 = st.columns(2)
        c1.metric(f"Best method on test months: {best}", f"{predictions[best]:.0f} mm")
        c2.metric("Disagreement between methods", f"{spread:.0f} mm")
    else:
        st.metric("Disagreement between methods", f"{spread:.0f} mm")
        st.caption("Not enough months to rank the methods on a test set.")

    table = pd.DataFrame({"Method": list(predictions), "Predicted rainfall (mm)": [round(v, 1) for v in values]})
    if results is not None:
        table = table.merge(results[["Method", "RMSE (mm)"]], on="Method", how="left")
        table = table.rename(columns={"RMSE (mm)": "Test RMSE (mm)"})
    st.dataframe(table, hide_index=True)

    plot_forecast(series, predictions, next_month, best)
    st.warning(
        "These are rough estimates from about 3 years of data. They are not guarantees, "
        "and this project does NOT predict floods."
    )


def tab_test(series):
    test, predictions, results, error = backtest(series)
    if error:
        st.info(f"Not enough data to run a fair test for this selection.\n\n{error}")
        return
    st.subheader("Actual vs predicted on months the models did not see")
    st.caption(
        f"The oldest months were used for training and the newest {TEST_MONTHS} months for testing "
        f"({test['month'].min():%b %Y} to {test['month'].max():%b %Y}). Time order is never shuffled."
    )
    plot_backtest(test, predictions)
    st.markdown("**Scores** (smaller is better; MAE = average error, RMSE = punishes big errors more)")
    st.dataframe(results, hide_index=True)
    detail = pd.DataFrame({"Month": test["month"].dt.strftime("%Y-%m").values,
                           "Actual (mm)": test["rainfall_mm"].round(1).values})
    for name, values in predictions.items():
        detail[name] = values.round(1)
    with st.expander("Show actual and predicted numbers for every test month"):
        st.dataframe(detail, hide_index=True)
    st.caption(
        f"Only {len(test)} test months, so these scores are rough. "
        "A simple baseline can beat the ML models when there is very little data."
    )


def tab_about():
    st.markdown(
        """
**Data.** Daily manual rain-gauge readings from stations in Assam (Jan 2021 to Dec 2023 in the file).
The original source is the file you downloaded; please cite its website in the README.

**Monthly rainfall.** Total rainfall recorded in a month divided by the number of stations that were
active that month. The file has no 0 mm days, so a day with no reading from an active station is
treated as dry. This assumption cannot be proven from the file.

**Methods compared.** Two simple baselines (last month, and the average of the same calendar month),
Linear Regression, and Random Forest. Scored with MAE and RMSE on a chronological test set.

**Limitations of rainfall prediction**
- Rainfall depends on many things not in this data (temperature, humidity, wind, monsoon and El Nino
  patterns). The models only see past rainfall and the calendar month.
- Only about 3 years of data: each calendar month appears 2 to 3 times, so seasonal patterns are barely learnable.
- Test sets are tiny, so scores change a lot if one month changes.
- The number of reporting stations changed over time and fell sharply during 2023.
- Many districts have only 1 or 2 stations, so a district number is a gauge reading, not a district average.
- Some values look unusual (for example the Darrang gauge reads far lower than its neighbours) and should be checked against the source.
- Predictions are for monthly totals only. This project does **not** predict floods or flood risk.
        """
    )


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Assam Rainfall Analysis", layout="wide")
    st.title("Assam Rainfall Analysis and Monthly Prediction")
    st.caption("A student machine learning project. It predicts monthly rainfall only, not floods.")

    try:
        state, district = load_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    # ---- Sidebar: choose a region ----
    st.sidebar.header("Choose a region")
    station_counts = (
        district[district["n_active_stations"] > 0]
        .groupby("district")["n_active_stations"].max().astype(int)
    )
    districts = sorted(station_counts.index)
    options = [ALL_ASSAM] + districts

    def label(name):
        if name == ALL_ASSAM:
            return name
        count = station_counts[name]
        return f"{name} ({count} station{'s' if count != 1 else ''})"

    region = st.sidebar.selectbox("Region", options, format_func=label)

    series, n_stations = get_series(region, state, district)
    st.sidebar.write(f"Stations in this selection: **{n_stations}**")
    if region != ALL_ASSAM and n_stations <= 2:
        st.sidebar.warning("Only 1 or 2 stations: this reflects a few gauges, not the whole district.")

    if series.empty:
        st.warning("There is no monthly data for this selection.")
        st.stop()

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Next-month forecast", "Test results", "About & limits"])
    with tab1:
        tab_overview(series, region)
    with tab2:
        tab_forecast(series, region)
    with tab3:
        tab_test(series)
    with tab4:
        tab_about()


main()