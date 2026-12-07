# Capstone 3: Restaurant Sales Forecasting

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone3-sales-forecasting.streamlit.app)

**Live app:** https://ihfc-capstone3-sales-forecasting.streamlit.app – filter sales by restaurant and date, see weekday/month/quarter patterns, top items, the model comparison and the 2022 forecast.

Fresh Analytics wants to understand and predict item demand across six restaurants, so it can plan production, purchasing and staff.
This project merges three tables of 2019–2021 sales, analyses where and when sales happen, and compares three ML models to forecast 2022.

## Results

| Question | Answer |
|---|---|
| Data | 109,600 rows = 1,096 days × 100 items, 6 restaurants, 2019-01-01 → 2021-12-31 |
| Overall pattern | Strong weekly rhythm on a yearly season. Items sold grew +9.0% (2020) and +7.0% (2021); revenue grew +14% and +12% |
| Day of week | Friday–Saturday peak (≈870 items/day); **Sunday is the weakest day** (≈436), about half the peak |
| Month / quarter | Peak in **July**, low in **December**; **Q2** is strongest and Q4 weakest, the same every year |
| Top restaurant | **Bob's Diner**, ≈99% of items *and* revenue (grew every year) |
| Most popular item | **Strawberry Smoothy** at Bob's Diner (236,337 sold) |
| Volume leader = money-per-day leader? | **Yes** (Bob's Diner). Among the five small stores, **no**: Fou Cher sells the fewest items but earns the most per day |
| Most expensive item | Blue Ribbon Fruity Vegi Lunch at Fou Cher (53.98, 881 kcal); every store's priciest item and its calories are in the notebook |

**Forecasting** (target = total items sold per day; test set = last 6 months, Jul–Dec 2021):

| Model | Test RMSE (items/day) | % of average daily sales |
|---|---|---|
| **Random Forest + linear trend** (chosen) | **52.5** | **7.8%** |
| Random Forest | 60.2 | 9.0% |
| Seasonal-naive reference (same day last week) | 69.3 | 10.4% |
| XGBoost | 74.9 | 11.2% |
| Linear Regression (one-hot weekday + month) | 152.3 | 22.8% |
| Linear Regression | 230.8 | 34.5% |

**2022 forecast:** 258,974 items (**+4.4%** vs 2021). Revenue is forecast with the same method: 2.64M (+10%).

![Forecast](partB_forecasting/outputs/forecast_next_year.png)

## How it works
- **Part A ([notebook](partA_prep_and_eda/notebook.ipynb))**
  - Load and check the 3 CSVs: no missing values, no impossible values; the 79% zero counts are real "not sold" days.
  - Merge into one table: date, item id, price, item count, item name, kcal, store id, store name, plus `sales_amount`.
  - EDA by weekday, month, quarter and restaurant, plus answers to the item and revenue questions.
- **Part B ([notebook](partB_forecasting/notebook.ipynb))**
  - Build a daily total series and date features (day of week, day of month, day of year, week, month, quarter, year, weekend and month start/end flags).
  - Use a time-based split with the last 6 months as the test set, then compare Linear Regression, Random Forest and XGBoost by RMSE.
  - Tune on a validation window inside the training data, so the test set is never used for tuning.
  - Plain trees cannot extrapolate growth: they forecast 2022 flat, although sales grow 7–9% a year. `TrendRF` (a log-linear trend plus a Random Forest on what's left) fixes this and also has the lowest test RMSE.
- **Dashboard design:** [wireframe](images/dashboard_wireframe.png), described in [CAPSTONE3_GUIDE.md](CAPSTONE3_GUIDE.md#9-final-dashboard-wireframe).

## Structure
```
Capstone3_Sales_Forecasting/
├── partA_prep_and_eda/  notebook.ipynb, outputs/ (charts, key_findings.csv), data/processed/ (merged, not committed)
├── partB_forecasting/   notebook.ipynb, outputs/ (RMSE table, forecasts, charts)
├── images/              flowcharts + dashboard wireframe
└── CAPSTONE3_GUIDE.md   step-by-step guide
```

## How to run
Run `pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter`, then run Part A and then Part B.
Each notebook finds the raw CSVs in `data/raw/` or in `../../Datasets/Capstone 3/`.

## Limits and next steps
- Only 3 years of history, and no holidays, promotions or weather in the data.
- The growth trend is assumed linear (in log terms).
- The forecast is the company total, which is ≈99% Bob's Diner.
- Next steps: per-store and per-item forecasts, holiday features, lag features with rolling-origin backtests, and SARIMA/Prophet as comparisons.
