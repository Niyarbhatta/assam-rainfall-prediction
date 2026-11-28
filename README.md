# Assam Rainfall Analysis and Prediction using Machine Learning

A beginner-friendly machine learning project that cleans historical rain-gauge data from Assam, analyses monthly rainfall patterns, compares simple prediction methods, and shows everything in an interactive Streamlit dashboard.

> **Important:** this project predicts **monthly rainfall totals only**. It does **not** predict floods or flood risk. The models are trained on about 3 years of data, so predictions are rough estimates and not reliable forecasts.

## What the project does

1. Cleans the raw daily rainfall CSV (dates, spelling, duplicates, invalid values)
2. Converts daily readings into monthly rainfall for all of Assam and for each district
3. Analyses seasonal patterns and saves graphs
4. Compares four methods using a **chronological** train/test split, scored with **MAE** and **RMSE**
5. Predicts the month after the data ends
6. Shows it all in a Streamlit dashboard with a district selector

## Dataset

- **Source:** https://nwdp.nwic.gov.in/en/dataset/rainfall-assam-manual-daily
- **Licence / terms of use:**  See the terms of use on the source page above. The dataset is not included in this repository; download it from the source.
- **Content:** manual daily rain-gauge readings, 11,270 rows from 38 stations in 15 districts, 8 Jan 2021 to 14 Dec 2023
- The dataset is not included in this repository. Download it from the source above and place the CSV in `data/raw/`.

### Data quality notes (found while inspecting the data)

- **No 0 mm days.** The smallest value is 0.01 mm, so a missing day could mean "no rain" or "not reported". This cannot be confirmed from the file.
- **Uneven station coverage.** Many stations stopped reporting during 2023 (from 38 active stations down to about 16-18 by August 2023), so later months are less comparable with earlier ones.
- **Large values.** 19 daily readings are above 300 mm (maximum 504.8 mm). They were kept, not deleted, because they appear on the same few dates at several stations and look like real heavy-rain events. They should be verified against the source.
- **Suspicious gauge.** The only Darrang station (Barnadi GD Site) never exceeds 20 mm per day and reads far lower than its neighbours. This may be a gauge or unit issue.

## How monthly rainfall is calculated

```
monthly rainfall = total rainfall recorded in the month / number of active stations
```

A station is "active" from its first to its last reading in the file. A day with no reading from an active station is treated as a dry day. This assumption cannot be proven, and if those days were actually unreported, monthly values are slightly too low.

Months at the end of the data are dropped if the month is incomplete or if fewer than 10 stations are still active. After this, the series covers **33 months (Jan 2021 to Sep 2023)**.

## Methods and evaluation

Inputs for each month: rainfall of the previous month, rainfall two months earlier, and the calendar month (as sine and cosine so that December and January are neighbours).

| Method | Idea |
|---|---|
| Baseline: last month | Predict this month = last month's rainfall |
| Baseline: calendar-month average | Predict the average of the same month in the training years |
| Linear Regression | Straight-line relationship between inputs and rainfall |
| Random Forest | Small ensemble of decision trees (`max_depth=3`) |

**Split:** the oldest 25 months (Mar 2021 to Mar 2023) are used for training and the newest 6 months (Apr to Sep 2023) for testing. Data is never shuffled.

## Results

![Dashboard](docs/dashboard.png)
Scores on the 6 test months (smaller is better):

| Method | MAE (mm) | RMSE (mm) |
|---|---|---|
| Baseline: calendar-month average | 117.8 | 136.0 |
| Linear Regression | 175.1 | 201.8 |
| Random Forest | 196.9 | 208.4 |
| Baseline: last month | 281.6 | 363.5 |

(Values are produced by `python src/train_models.py` and saved in `outputs/model_results.csv`. Random Forest scores can differ slightly between library versions.)

**What this shows**

- The simple calendar-month average beat both machine learning models. With only 25 training months, each calendar month appears about twice, so the models have little to learn beyond the seasonal pattern.
- Both ML models beat "last month", so knowing the season helps.
- With only 6 test months, these scores are rough, and a single unusual month can change the ranking.

![Monthly rainfall](outputs/monthly_rainfall_timeline.png)
![Actual vs predicted on test months](outputs/actual_vs_predicted_test.png)

## Limitations of rainfall prediction

- Rainfall depends on many things not in this data (temperature, humidity, wind, monsoon and El Nino patterns). The models only see past rainfall and the calendar month.
- Only about 3 years of data, so seasonal patterns are barely learnable.
- Tiny test set, so scores are unstable.
- The station network changed over time.
- Many districts have only 1-2 stations, so district values reflect a few gauges and not a whole district. District predictions are only indicative, and the methods often disagree by hundreds of mm.
- "Next month" means the month after the data ends, not necessarily next month from today.
- The project does not predict floods.

## Project structure

```
assam-rainfall-prediction/
├── app.py                  Streamlit dashboard
├── requirements.txt
├── data/
│   ├── raw/                put the original CSV here (not included)
│   └── processed/          cleaned and monthly files (created by the scripts)
├── src/
│   ├── data_cleaning.py    clean the raw daily data
│   ├── monthly_data.py     daily -> monthly rainfall
│   ├── analysis.py         seasonal analysis and graphs
│   ├── features.py         model inputs (shared)
│   ├── train_models.py     baselines, Linear Regression, Random Forest, MAE/RMSE
│   └── predict.py          predict the month after the data ends
└── outputs/                graphs and result tables
```

## How to run (Windows)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Put the CSV in `data/raw/`. If its filename differs from `rainfall_manual_daily_assam_as_2021_2025.csv`, change `CSV_FILE_NAME` at the top of `src/data_cleaning.py`. Then run, in order, from the project's main folder:

```
python src/data_cleaning.py
python src/monthly_data.py
python src/analysis.py
python src/train_models.py
python src/predict.py
streamlit run app.py
```

## Possible improvements

- Use a longer rainfall record (10+ years)
- Add other inputs such as temperature, humidity and monsoon indices
- Evaluate with several time-based splits instead of one
- Build district models only where enough stations and years exist

## Author

Niyar Bhatta, B.Tech Robotics and Artificial Intelligence (2nd year)