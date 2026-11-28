"""
analysis.py
Step 3b: Analyze monthly rainfall patterns and save graphs.

Reads the files made by monthly_data.py and saves 4 graphs in outputs/:
  1. monthly_rainfall_timeline.png   rainfall for every month
  2. average_by_calendar_month.png   average rainfall for Jan, Feb, ... Dec
  3. yearly_comparison.png           each year drawn as its own line
  4. district_average_rainfall.png   average monthly rainfall per district

Run from the project's main folder (run monthly_data.py first):
    python src/analysis.py
"""

from pathlib import Path
import calendar

import matplotlib
matplotlib.use("Agg")          # save graphs to files; do not open pop-up windows
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_state.csv"
DISTRICT_PATH = PROJECT_DIR / "data" / "processed" / "rainfall_monthly_district.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

MONSOON_MONTHS = [6, 7, 8, 9]   # June to September


def load_monthly(path, needed_columns):
    """Load a monthly CSV and check it has the columns we need."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find: {path}\nRun 'python src/monthly_data.py' first."
        )
    df = pd.read_csv(path, parse_dates=["month"])
    missing = [c for c in needed_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path.name}: {missing}")
    if df.empty:
        raise ValueError(f"{path.name} has no rows.")
    return df


def save_figure(fig, name):
    """Save a figure into the outputs folder and close it."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved graph: {path}")


def plot_timeline(state):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(state["month"], state["rainfall_mm"], marker="o", color="tab:blue")
    ax.set_title("Monthly rainfall (average per active station)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.grid(alpha=0.3)
    save_figure(fig, "monthly_rainfall_timeline.png")


def plot_calendar_average(state):
    avg = state.groupby("month_number")["rainfall_mm"].mean()
    count = state.groupby("month_number")["rainfall_mm"].count()
    avg = avg.reindex(range(1, 13))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([calendar.month_abbr[m] for m in avg.index], avg.values, color="tab:green")
    ax.set_title("Average rainfall by calendar month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average rainfall (mm)")
    ax.grid(axis="y", alpha=0.3)
    ax.text(
        0.01, 0.95,
        "Each bar averages only 2-3 years of data",
        transform=ax.transAxes, fontsize=9, va="top",
    )
    save_figure(fig, "average_by_calendar_month.png")
    return avg, count


def plot_yearly_comparison(state):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for year, group in state.groupby("year"):
        ax.plot(group["month_number"], group["rainfall_mm"], marker="o", label=str(year))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([calendar.month_abbr[m] for m in range(1, 13)])
    ax.set_title("Monthly rainfall: year-by-year comparison")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rainfall (mm)")
    ax.legend(title="Year")
    ax.grid(alpha=0.3)
    save_figure(fig, "yearly_comparison.png")


def plot_district_average(district):
    # Use only months where the district had at least one active station
    valid = district[district["n_active_stations"] > 0]
    avg = valid.groupby("district")["rainfall_mm"].mean().sort_values()
    stations = valid.groupby("district")["n_active_stations"].max()

    fig, ax = plt.subplots(figsize=(9, 6))
    labels = [f"{name} ({stations[name]} st.)" for name in avg.index]
    ax.barh(labels, avg.values, color="tab:orange")
    ax.set_title("Average monthly rainfall by district")
    ax.set_xlabel("Average monthly rainfall (mm)")
    ax.text(
        0.99, 0.02,
        "st. = max number of stations. Districts with 1 station\n"
        "reflect a single gauge, not the whole district.",
        transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
    )
    ax.grid(axis="x", alpha=0.3)
    save_figure(fig, "district_average_rainfall.png")
    return avg


def print_summary(state, avg_by_month, count_by_month):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print(f"Months analysed: {len(state)} "
          f"({state['month'].min().strftime('%Y-%m')} to {state['month'].max().strftime('%Y-%m')})")

    wettest = state.loc[state["rainfall_mm"].idxmax()]
    driest = state.loc[state["rainfall_mm"].idxmin()]
    print(f"Wettest month: {wettest['month'].strftime('%Y-%m')} ({wettest['rainfall_mm']:.1f} mm)")
    print(f"Driest month:  {driest['month'].strftime('%Y-%m')} ({driest['rainfall_mm']:.1f} mm)")

    print("\nAverage rainfall by calendar month (mm) and years of data behind it:")
    table = pd.DataFrame({
        "month": [calendar.month_abbr[m] for m in avg_by_month.index],
        "avg_mm": avg_by_month.round(1).values,
        "n_years": count_by_month.reindex(avg_by_month.index).fillna(0).astype(int).values,
    })
    print(table.to_string(index=False))

    print("\nShare of yearly rainfall that falls in June-September (complete years only):")
    for year, group in state.groupby("year"):
        if group["month_number"].nunique() == 12:
            total = group["rainfall_mm"].sum()
            monsoon = group[group["month_number"].isin(MONSOON_MONTHS)]["rainfall_mm"].sum()
            print(f"  {year}: {monsoon / total * 100:.0f}%  "
                  f"(yearly total {total:.0f} mm, average per station)")


def main():
    try:
        state = load_monthly(
            STATE_PATH, ["month", "rainfall_mm", "year", "month_number"]
        )
        district = load_monthly(
            DISTRICT_PATH,
            ["district", "month", "rainfall_mm", "n_active_stations"],
        )
        state = state.dropna(subset=["rainfall_mm"])

        plot_timeline(state)
        avg_by_month, count_by_month = plot_calendar_average(state)
        plot_yearly_comparison(state)
        plot_district_average(district)
        print_summary(state, avg_by_month, count_by_month)
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")


if __name__ == "__main__":
    main()