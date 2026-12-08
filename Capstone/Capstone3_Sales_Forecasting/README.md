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

## Files in this capstone

Back to: [Capstones overview](../README.md) · [Main README](../../README.md)

### Guides and plans
| Document | What it covers |
|---|---|
| [Step-by-step guide](CAPSTONE3_GUIDE.md) | Problem statement, data gotchas, flowcharts, every step with checks, troubleshooting |

**Jump into the guide:** [1. Problem statement](CAPSTONE3_GUIDE.md#1-problem-statement) · [2. Our data: verified facts and gotchas](CAPSTONE3_GUIDE.md#2-our-data-verified-facts-and-gotchas) · [3. Flowcharts](CAPSTONE3_GUIDE.md#3-flowcharts) · [4. Goal, how the guide works, time plan](CAPSTONE3_GUIDE.md#4-goal-how-the-guide-works-time-plan) · [5. Project structure (Stage 0)](CAPSTONE3_GUIDE.md#5-project-structure-stage-0) · [6. Part A: Prep, EDA and business questions](CAPSTONE3_GUIDE.md#6-part-a-prep-eda-and-business-questions) · [7. Part B: Forecasting](CAPSTONE3_GUIDE.md#7-part-b-forecasting) · [8. Finish](CAPSTONE3_GUIDE.md#8-finish) · [9. Final dashboard wireframe](CAPSTONE3_GUIDE.md#9-final-dashboard-wireframe) · [10. Troubleshooting](CAPSTONE3_GUIDE.md#10-troubleshooting) · [11. Final checklist](CAPSTONE3_GUIDE.md#11-final-checklist)

### Notebooks and outputs

**Part A: data prep, EDA & business questions**: [notebook.ipynb](partA_prep_and_eda/notebook.ipynb)

- Charts: [Outlier boxplots](partA_prep_and_eda/outputs/outlier_boxplots.png) · [Overall daily sales](partA_prep_and_eda/outputs/overall_daily_sales.png) · [Priciest item per store](partA_prep_and_eda/outputs/priciest_item_per_store.png) · [Restaurant by month](partA_prep_and_eda/outputs/restaurant_by_month.png) · [Restaurant by weekday](partA_prep_and_eda/outputs/restaurant_by_weekday.png) · [Restaurant by year](partA_prep_and_eda/outputs/restaurant_by_year.png) · [Restaurant totals](partA_prep_and_eda/outputs/restaurant_totals.png) · [Revenue per day by store](partA_prep_and_eda/outputs/revenue_per_day_by_store.png) · [Sales by month](partA_prep_and_eda/outputs/sales_by_month.png) · [Sales by quarter](partA_prep_and_eda/outputs/sales_by_quarter.png) · [Sales by weekday](partA_prep_and_eda/outputs/sales_by_weekday.png) · [Top 10 items](partA_prep_and_eda/outputs/top10_items.png)
- [key_findings.csv](partA_prep_and_eda/outputs/key_findings.csv): Answers to the business questions

**Part B: forecasting (LR vs RF vs XGBoost)**: [notebook.ipynb](partB_forecasting/notebook.ipynb)

- Charts: [Actual vs predicted](partB_forecasting/outputs/actual_vs_predicted.png) · [Feature importance](partB_forecasting/outputs/feature_importance.png) · [Forecast next year](partB_forecasting/outputs/forecast_next_year.png) · [RMSE comparison](partB_forecasting/outputs/rmse_comparison.png) · [Target daily series](partB_forecasting/outputs/target_daily_series.png) · [Train test split](partB_forecasting/outputs/train_test_split.png)
- [forecast_next_year.csv](partB_forecasting/outputs/forecast_next_year.csv): Daily 2022 forecast with 95% interval
- [forecast_next_year_revenue.csv](partB_forecasting/outputs/forecast_next_year_revenue.csv): Daily 2022 revenue forecast
- [rmse_comparison.csv](partB_forecasting/outputs/rmse_comparison.csv): Test RMSE of every model

### Live app
Sales dashboard + 2022 forecast: **https://ihfc-capstone3-sales-forecasting.streamlit.app**

| File | Purpose |
|---|---|
| [app/streamlit_app.py](app/streamlit_app.py) | The Streamlit app |
| [app/requirements.txt](app/requirements.txt) | Pinned package versions used on Streamlit Cloud |
| [app/assets/sales_nonzero.csv.gz](app/assets/sales_nonzero.csv.gz) | Compact sales history (non-zero rows) |
| [app/assets/items.csv](app/assets/items.csv) | Menu items with price, kcal and restaurant |
| [app/assets/forecast_next_year.csv](app/assets/forecast_next_year.csv) | 2022 daily forecast |
| [app/assets/forecast_next_year_revenue.csv](app/assets/forecast_next_year_revenue.csv) | 2022 revenue forecast |
| [app/assets/rmse_comparison.csv](app/assets/rmse_comparison.csv) | Model comparison |

### Images
[Dashboard wireframe (PNG)](images/dashboard_wireframe.png) · [Dashboard wireframe (SVG)](images/dashboard_wireframe.svg) · [Flowchart A original](images/flowchart_A_original.png) · [Flowchart B original](images/flowchart_B_original.png)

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
