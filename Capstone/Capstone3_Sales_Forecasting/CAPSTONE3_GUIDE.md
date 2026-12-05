# Capstone 3: Sales Forecasting

> **One file with everything for Capstone 3:** the problem statement, facts checked against our data, both flowcharts, the project structure, the full step-by-step guide and the final dashboard wireframe.
> Sources: the course problem statement PDF, plus the 3 linked artifacts from *"START HERE: Capstone Artifact Links"*:
> - Flowchart A (data prep & business analysis): https://claude.ai/artifact/CcSoJazs62R4dxMvzZBuxr
> - Flowchart B (forecasting models): https://claude.ai/artifact/5LGGqKRnaysApMU4ugT4MH
> - Project structure, step-by-step guide & dashboard wireframe: https://claude.ai/artifact/LuzCDzz4YitAvbAFPtkYXU
>
> ℹ️ The original guide deliberately has **no code**; it names the idea and the pandas or scikit-learn tool. The code snippets below are **my starter hints**, added so you can move faster. Treat them as suggestions and write your own.

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Our data: verified facts and gotchas](#2-our-data-verified-facts-and-gotchas)
3. [Flowcharts](#3-flowcharts)
4. [Goal, how the guide works, time plan](#4-goal-how-the-guide-works-time-plan)
5. [Project structure (Stage 0)](#5-project-structure-stage-0)
6. [Part A: Prep, EDA and business questions (phases 1–7)](#6-part-a-prep-eda-and-business-questions)
7. [Part B: Forecasting (phases 1–7)](#7-part-b-forecasting)
8. [Finish: README, PDF, GitHub, resume](#8-finish)
9. [Final dashboard wireframe](#9-final-dashboard-wireframe)
10. [Troubleshooting](#10-troubleshooting)
11. [Final checklist](#11-final-checklist)

---

## 1. Problem statement

**Fresh Analytics** wants to understand and predict the **demand for items across restaurants**, so it can forecast item sales over the years and plan better.

**Datasets (from the brief)**

| File | Columns | Meaning |
|---|---|---|
| `restaurants.csv` | id, name | one row per restaurant/store |
| `items.csv` | id, store_id, name, kcal, cost | one row per item (cost = listed unit price) |
| `sales.csv` | date, item, price, item_count | count of an item sold at a store on a date |

**Tasks (from the brief)**
- **Preliminary analysis:** import; examine shape and structure, and look for outliers; **merge** into one dataset with *date, item id, price, item count, item name, kcal, store id, store name*.
- **EDA:** (a) overall sales pattern; (b) sales by day of week; (c) trends by month of year; (d) sales by quarter averaged over the years; (e) compare restaurants: which had the most sales, and each restaurant's sales by year, month and day.
- **Business questions:** (f) most popular items overall and the stores selling them, plus the most popular item at each store; (g) is the highest-volume store also making the most money per day?; (h) the most expensive item at each restaurant and its calorie count.
- **Forecasting:** build and compare **linear regression, random forest and XGBoost**; generate date features (day of week, quarter, month, year, day of month, …); use the **last six months as the test set**; compare by **RMSE**; use the best model to **forecast the next year**.

---

## 2. Our data: verified facts and gotchas

> I checked these against `Capstone/Datasets/Capstone 3/`. They are **not** in the guide.

| Item | Value |
|---|---|
| Restaurants | **6**, in a file named **`resturants.csv`** ⚠️ (typo, missing "a"): Bob's Diner, Beachfront Bar, Sweet Shack, Fou Cher, Corner Cafe, Surfs Up |
| Items | **100** items. Per store: 1→24, 2→6, 3→8, 4→28, 5→24, 6→10 |
| Sales | **109,600 rows** = **1,096 days × 100 items**, a complete day × item grid |
| Date range | **2019-01-01 → 2021-12-31** (3 full years) → test = **2021-07-01 → 2021-12-31** |
| `sales.csv` columns | `date, item_id, price, item_count`. It has **`item_id`, not the item name** (the brief's dictionary says "item"), so join on `item_id` |
| Zero counts | **86,116 rows (≈79%) have `item_count = 0`**: the item wasn't sold that day. These are real zeros, not missing data. **Keep them** (they matter for daily totals and per-day averages) |
| Negatives / bad prices | none (0 negative counts, 0 prices ≤ 0). Max `item_count` = 570 |
| Duplicate item names | 5 names exist at more than one store (e.g. *Milky Cake*, *Frozen Milky Smoothy*). Decide whether to **rank items by id or by name** (step 6.1) and log the choice |

---

## 3. Flowcharts

### 3.1 Flowchart A: from raw CSVs to business answers

![Flowchart A (original)](images/flowchart_A_original.png)

```mermaid
flowchart LR
    classDef pre fill:#4a90e2,color:#fff
    classDef eda fill:#5cb85c,color:#fff
    classDef ds fill:#f0a030,color:#fff
    classDef hand fill:#9b7fe6,color:#fff
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb

    subgraph PRE[Preliminary analysis]
      A1[1 Set up and load]:::pre --> A2[2 Inspect the data]:::pre --> A3[3 Merge into one table]:::pre
    end
    subgraph EDA[Exploratory analysis]
      A4[4 Sales over time]:::eda --> A5[5 Compare restaurants]:::eda
    end
    subgraph DS[Data science]
      A6[6 Items and revenue]:::ds
    end
    subgraph HO[Hand off]
      A7[7 Save and hand off]:::hand
    end
    A3 --> A4
    A5 --> A6 --> A7

    A1 --- s11[1.1 Open Colab, import pandas & plotting libs]:::task --- s12[1.2 Upload the three CSV files]:::task --- s13[1.3 Load each with read_csv]:::task
    A2 --- s21[2.1 Shape, head, info of each file]:::task --- s22[2.2 Missing values & duplicates]:::task --- s23[2.3 Convert date to datetime]:::task --- s24[2.4 Spot outliers: describe + box plots]:::task
    A3 --- s31[3.1 Join items with restaurants on store id]:::task --- s32[3.2 Join sales with items on item id]:::task --- s33[3.3 Check row counts & nulls after each join]:::task --- s34[3.4 Keep the 8 listed columns, add sales = price x count]:::task
    A4 --- s41[4.1 Overall sales over time]:::task --- s42[4.2 Sales by day of week]:::task --- s43[4.3 Sales by month of year]:::task --- s44[4.4 Sales by quarter, averaged over years]:::task
    A5 --- s51[5.1 Total sales per restaurant, top one]:::task --- s52[5.2 Each restaurant's sales by year]:::task --- s53[5.3 ... by month]:::task --- s54[5.4 ... by day]:::task
    A6 --- s61[6.1 Top items overall and stores that sell them]:::task --- s62[6.2 Most popular item at each store]:::task --- s63[6.3 Is the top-volume store also top in money per day?]:::task --- s64[6.4 Priciest item per restaurant and its kcal]:::task
    A7 --- s71[7.1 Save the merged table as CSV]:::task --- s72[7.2 Write 5 findings, each with a number]:::task --- s73[7.3 Continue to Flowchart B: forecasting]:::task
```
> Note on the board: *the sales.csv snapshot shows item_id and price, while the data dictionary lists item name. Join on item id and take the name from items.csv.*

### 3.2 Flowchart B: forecasting item sales

![Flowchart B (original)](images/flowchart_B_original.png)

```mermaid
flowchart LR
    classDef prep fill:#4a90e2,color:#fff
    classDef model fill:#5cb85c,color:#fff
    classDef fc fill:#f0a030,color:#fff
    classDef dl fill:#9b7fe6,color:#fff
    classDef dec fill:#f0a030,color:#fff,stroke:#c07810
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb

    B1[1 Build the daily series]:::prep --> B2[2 Create features]:::prep --> B3[3 Split by time]:::prep --> B4[4 Train three models]:::model --> B5[5 Compare with RMSE]:::model --> D{RMSE good enough?}:::dec
    D -- Yes --> B6[6 Forecast next year]:::fc --> B7[7 Report and hand off]:::dl
    D -- "No: tune" --> B4

    B1 --- t11[1.1 Load merged table from Flowchart A]:::task --- t12[1.2 Add up items sold per day = target]:::task --- t13[1.3 Sort by date, check for missing days]:::task --- t14[1.4 Plot the target to confirm its shape]:::task
    B2 --- t21[2.1 Day of week, day of month]:::task --- t22[2.2 Month, quarter, year]:::task --- t23[2.3 Week of year, weekend flag]:::task --- t24[2.4 Check no feature uses future data]:::task
    B3 --- t31[3.1 Test set = last 6 months]:::task --- t32[3.2 Train set = everything before it]:::task --- t33[3.3 No shuffling: keep time order]:::task --- t34[3.4 Check the two date ranges don't overlap]:::task
    B4 --- t41[4.1 Linear regression]:::task --- t42[4.2 Random forest]:::task --- t43[4.3 XGBoost]:::task --- t44[4.4 Fit each on train, predict the test set]:::task
    B5 --- t51[5.1 RMSE of each model on the test set]:::task --- t52[5.2 Table of the three RMSE values]:::task --- t53[5.3 Plot actual vs predicted for each model]:::task
    B6 --- t61[6.1 Refit the best model on all the data]:::task --- t62[6.2 Build next year's dates, same features]:::task --- t63[6.3 Predict and plot with the history]:::task
    B7 --- t71[7.1 Save the forecast as a CSV]:::task --- t72[7.2 Say which model won and why]:::task --- t73[7.3 Write limits and next steps]:::task
```
> **Rules on the board:** the test set is the last 6 months, never a random split. Tuning means changing features or model settings, then retraining; **stop after 3 tries** and keep the best result. RMSE is in the same unit as the target, so **lower is better**.

### 3.3 The train / test split on our timeline

```mermaid
gantt
    title Time-based split (no shuffling)
    dateFormat YYYY-MM-DD
    axisFormat %b %Y
    section Data
    Train (2.5 years)          :done, 2019-01-01, 2021-06-30
    Test (last 6 months)       :active, 2021-07-01, 2021-12-31
    section Forecast
    Next year (refit on all)   :crit, 2022-01-01, 2022-12-31
```

---

## 4. Goal, how the guide works, time plan

**Ultimate goal.** By the end you'll have: (1) **one clean merged sales table**, (2) **clear answers** about how sales move by day, month, quarter and restaurant, and which items and stores matter most, (3) **three forecasting models compared by RMSE**, (4) **a forecast of next year's sales** from the best model, and (5) **a final dashboard** a manager can read in one minute.

> **The one sentence to remember:** build the clean table, learn the patterns, teach three models the past, test them on the last 6 months, and use the winner to look one year ahead.

**How the guide works.** It follows the two flowcharts exactly: Flowchart A (data prep, EDA, business questions) has 7 phases, and Flowchart B (forecasting) has 7 phases. Every step has **Do / Check / If it breaks**, and every phase ends with a 💾 **Save point** (a Git commit message).

**Time plan (about 6 days)**

| Day | Work |
|---|---|
| 1 | Stage 0 + Flowchart A phases 1–3 |
| 2 | Phases 4–5 |
| 3 | Phases 6–7 |
| 4 | Flowchart B phases 1–4 |
| 5 | Phases 5–7 |
| 6 | Dashboard, README, summary PDF, GitHub |

---

## 5. Project structure (Stage 0)

Create this exactly. The two notebooks match the two flowcharts.

```
sales-forecasting-capstone/
├── README.md
├── requirements.txt
├── .gitignore
├── partA_prep_and_eda/
│   ├── notebook.ipynb
│   ├── data/
│   │   ├── raw/            # restaurants.csv, items.csv, sales.csv   (NOT committed)
│   │   └── processed/      # merged_sales.csv
│   └── outputs/            # charts and tables from the EDA
├── partB_forecasting/
│   ├── notebook.ipynb
│   └── outputs/            # RMSE table, actual-vs-predicted chart, forecast_next_year.csv
├── dashboard/
│   └── dashboard_wireframe.md
└── report/
    └── capstone3_summary.pdf
```

| Folder or file | Purpose | Committed to GitHub? |
|---|---|---|
| README.md | the first page a visitor sees: goal, results, how to run | Yes |
| requirements.txt | pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, jupyter | Yes |
| .gitignore | tells Git which files to skip | Yes |
| partA_prep_and_eda/notebook.ipynb | all of Flowchart A | Yes, with outputs visible |
| partA…/data/raw | the three original CSVs | **No** (keep a copy in Drive) |
| partA…/data/processed/merged_sales.csv | the merged table, handed off to Part B | Yes if under ~50 MB, otherwise no |
| partA…/outputs | saved charts and tables | Yes |
| partB_forecasting/notebook.ipynb | all of Flowchart B | Yes, with outputs visible |
| partB…/outputs | RMSE table, charts, forecast CSV | Yes |
| dashboard/dashboard_wireframe.md | the text wireframe from section 9 | Yes |
| report/capstone3_summary.pdf | the final 8-slide summary | Yes |

**.gitignore (plain lines):** the raw data folder path, `*.zip`, `.ipynb_checkpoints/`, `__pycache__/`.
**Naming rules:** lowercase, no spaces, underscores between words. Name charts by what they show, e.g. `sales_by_weekday.png`.

**Stage 0 steps (about 45 min, once):**

| Step | Do | Check / If it breaks |
|---|---|---|
| **S0.1** | GitHub → New repository `sales-forecasting-capstone`, Public, *Add a README* | repo page shows README.md; name taken → add initials and use that name everywhere |
| **S0.2** | build the folder tree; add an empty `.gitkeep` in folders that would otherwise be empty (outputs, processed, dashboard, report), via GitHub's web editor (*Add file → Create new file → `folder/.gitkeep`*) or in Colab | tree on GitHub matches. A missing folder has no file inside, so add its `.gitkeep` |
| **S0.3** | `requirements.txt` (one library per line) + `.gitignore` | both appear in the repo root |
| **S0.4** | Colab notebook for Part A → connect Drive → clone the repo → rename it `notebook.ipynb` (second notebook later for Part B) | Colab file panel shows the repo. Pop-up blocked → allow pop-ups. Clone not-found → private repo or name misspelled |
| **S0.5** | upload `resturants.csv`, `items.csv`, `sales.csv` to Drive → copy to `partA_prep_and_eda/data/raw/` | exactly three non-empty files. Names differ → keep the real names everywhere |
| **S0.6** | first markdown cell: **Decisions log** heading. Add one line every time you make a choice (outliers, target, which model won); it becomes your interview explanation | 💾 `S0: repository, folders and raw data in place` |

---

## 6. Part A: Prep, EDA and business questions

Work in `partA_prep_and_eda/notebook.ipynb`. Each phase matches the box with the same number in Flowchart A.

### Phase 1: Set up and load
- **1.1 Imports:** pandas, numpy, matplotlib and seaborn in the first cell; set the plot style once. *Check:* it runs and prints the pandas version. *Breaks:* `ModuleNotFoundError` → pip install, restart.
- **1.2** The files are already in `data/raw/` (S0.5), so list the folder from the notebook.
- **1.3 Load each with `read_csv`** into `restaurants`, `items` and `sales`, and print 5 rows of each. *Check:* they match the snapshots (restaurants: id, name; items: id, store_id, name, kcal, cost; sales: date, item_id, price, item_count). *Breaks:* `FileNotFoundError` → list the folder and copy the exact name; one giant column → try `sep=';'`.

```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid'); print(pd.__version__)
RAW = 'partA_prep_and_eda/data/raw/'
restaurants = pd.read_csv(RAW + 'resturants.csv')     # our real file name
items       = pd.read_csv(RAW + 'items.csv')
sales       = pd.read_csv(RAW + 'sales.csv')
for n, d in [('restaurants', restaurants), ('items', items), ('sales', sales)]:
    print(n, d.shape); display(d.head())
```
💾 `A1: libraries and three tables loaded`

### Phase 2: Inspect the data
- **2.1** Shape, head and info → a small markdown table of rows, columns and dtypes for each file. *Check:* you can say how many restaurants, items and sales rows exist (6 / 100 / 109,600).
- **2.2 Missing and duplicates:** count missing values per column and fully duplicated rows, decide per column, and log it. *Check:* the counts are zero or explained.
- **2.3 Date → datetime**, then print the min and max. *Check:* a sensible range (2019-01-01 → 2021-12-31). *Breaks:* if some rows fail, find them, look at the text, fix or drop.
- **2.4 Outliers:** use `describe()` and a box plot for `price` and `item_count`. Very large counts (e.g. 136, max 570) can be **real busy days**, not mistakes. **Rule:** remove only impossible values (negative counts, zero or negative prices); keep big but plausible ones, because they're real demand. *(Ours: no impossible values. The ~79% zero counts are "not sold", so keep them.)*

```python
sales['date'] = pd.to_datetime(sales['date'])
print(sales['date'].min(), sales['date'].max())
print(sales[['price', 'item_count']].describe())
print('zero-count rows:', (sales['item_count'] == 0).mean().round(3))
sns.boxplot(x=sales.loc[sales.item_count > 0, 'item_count'])
```
💾 `A2: data inspected, dates fixed, outliers decided`

### Phase 3: Merge into one table
- **3.1 Items ⨝ restaurants:** match `items.store_id` → `restaurants.id`. Both tables have `id` and `name`, so **rename first** (`item_id`, `item_name`, `store_id`, `store_name`). *Check:* row count = number of items (100).
- **3.2 Sales ⨝ items** on `item_id`. *Check:* row count = number of sales rows (109,600). *Breaks:* if the count grows, items has duplicate ids (remove them first). Empty names mean the id columns have different types, so convert both.
- **3.3** Print the row count and null count after each join. *Check:* no sales row lost its item or store.
- **3.4 Keep the 8 listed columns + add `sales_amount = price × item_count`.** Use `price` from sales.csv (the price paid that day); `cost` in items.csv is the listed unit price. Note both in the Decisions log. *Check:* 9 columns, no nulls.

```python
it = items.rename(columns={'id': 'item_id', 'name': 'item_name'})
rs = restaurants.rename(columns={'id': 'store_id', 'name': 'store_name'})
items_rs = it.merge(rs, on='store_id', how='left');           print(items_rs.shape)   # 100 rows
master = sales.merge(items_rs, on='item_id', how='left');    print(master.shape)     # 109,600 rows
print(master.isna().sum().sum())
master['sales_amount'] = master['price'] * master['item_count']
master = master[['date', 'item_id', 'price', 'item_count', 'item_name', 'kcal',
                 'store_id', 'store_name', 'sales_amount']]
```
💾 `A3: merged master table with sales amount`

### Phases 4 and 5: Sales over time, compare restaurants
For every chart: a title, axis labels and units, save it to `partA_prep_and_eda/outputs/`, and **one line underneath starting "Observation:"**. *A chart without an observation isn't finished.*

First add helper columns from the date: `year`, `quarter`, `month`, `day_of_week`. Do this once and reuse them.

**Phase 4: Sales over time**
- **4.1 Overall:** add up sales per day (or per week if daily is too noisy) and draw a line chart. *Check:* describe the shape in one sentence (rising, flat, seasonal, spikes?). *Breaks:* a solid block of line → aggregate to weeks or months.
- **4.2 Day of week:** average daily sales for each weekday, as a bar chart in **Monday→Sunday order**. *Check:* name the best and weakest days and the gap in %. *Breaks:* alphabetical order → set the order explicitly.
- **4.3 Month of year:** average sales per month (Jan–Dec) across all years. *Check:* the peak and low season. Plot one line per year to see whether the pattern repeats.
- **4.4 Quarter, averaged over years:** Q1–Q4 bars. *Check:* the strongest quarter, and whether it matches the monthly view. *Breaks:* an incomplete first or last year makes a quarter look low, so compare only complete years (ours are all complete).

```python
master['year'] = master.date.dt.year; master['quarter'] = master.date.dt.quarter
master['month'] = master.date.dt.month; master['day_of_week'] = master.date.dt.day_name()
daily = master.groupby('date')[['item_count', 'sales_amount']].sum()
daily['item_count'].resample('W').sum().plot(title='Items sold per week')
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
by_wd = daily.groupby(daily.index.day_name())['item_count'].mean().reindex(order)
```
💾 `A4: time patterns explored`

**Phase 5: Compare restaurants**
- **5.1 Totals per restaurant:** group by store name, add up item count **and** sales amount, and rank. *Check:* name the top restaurant **by items** and **by money**; they may differ, so say so if they do.
- **5.2 By year:** one line or grouped bar per restaurant. *Check:* which are growing, flat or falling.
- **5.3 By month:** ideally a **heatmap** with restaurants as rows and months as columns. *Check:* point to one restaurant with a distinct seasonal pattern.
- **5.4 By day:** day of week (and optionally day of month) per restaurant. *Check:* is weekend strength the same for every restaurant?
- **Write-up:** three observations that differ from each other, each with a number.

💾 `A5: restaurants compared`

### Phase 6: Items and revenue (the business questions)
Answer each with **a small table, a chart and one sentence with a number**.
- **6.1 Most popular items overall, and where they sell:** rank items by total item count (top 10); for each, list the stores and how much each sold. *Check:* a ranked top-10 table + bar chart. *Breaks:* the same name can appear at more than one store with different ids (5 names do in our data), so decide whether to rank by id or name and log it.
- **6.2 Most popular item at each store:** one row per restaurant with the item name and count (show both on a tie).
- **6.3 Is the highest-volume store also making the most money per day?** Volume = total items sold. Money per day = total sales amount ÷ number of days that store had sales. Rank stores both ways side by side. *Check:* answer **yes or no**, naming both top stores. A store selling many cheap items can lead in volume but not money.
- **6.4 Most expensive item at each restaurant, and its calories:** one row per store with item name, price and kcal (list all on a tie).

```python
vol = master.groupby('store_name')['item_count'].sum().rank(ascending=False)
days = master[master.item_count > 0].groupby('store_name')['date'].nunique()
money_day = (master.groupby('store_name')['sales_amount'].sum() / days).rank(ascending=False)
pd.DataFrame({'rank_volume': vol, 'rank_money_per_day': money_day}).sort_values('rank_volume')

priciest = items_rs.loc[items_rs.groupby('store_name')['cost'].transform('max') == items_rs['cost'],
                        ['store_name', 'item_name', 'cost', 'kcal']]
```
💾 `A6: item and revenue questions answered`

### Phase 7: Save and hand off
- **7.1** Write `master` to `partA_prep_and_eda/data/processed/merged_sales.csv` and print its shape. *Check:* reopening gives the same rows and columns.
- **7.2 Key findings:** 5 findings, **each with a number** (shapes, not content: the best weekday, the peak month, the top restaurant, the top item, whether volume and money agree), in a markdown cell titled *Key findings*. Every finding names its chart or table.
- **7.3** Add one markdown cell saying what Part B uses: `merged_sales.csv`. Commit everything.

💾 `A7: Part A complete, merged table saved`

---

## 7. Part B: Forecasting

Work in `partB_forecasting/notebook.ipynb`, created the same way as S0.4. *Forecasting means learning the pattern from the past, then predicting days the model hasn't seen.*

### Phase 1: Build the daily series
- **1.1** Read `merged_sales.csv` from Part A and **re-convert `date`** (a CSV forgets types). *Check:* the shape matches A7.1.
- **1.2 Target = daily total items sold** across all restaurants (one number per date). Log it. (For a money forecast, repeat the whole of Part B with `sales_amount` as the target; **don't mix the two** in one comparison.) *Check:* one row per date, no repeats.
- **1.3** Sort by date and compare with a full calendar from the first date to the last. Decide what a missing day means: closed (use 0) or a data gap (leave it out). *(Ours: 1,096 of 1,096 days are present.)*
- **1.4** Plot the daily series. *Check:* the same shape as Part A 4.1.

```python
df = pd.read_csv('partA_prep_and_eda/data/processed/merged_sales.csv', parse_dates=['date'])
y = df.groupby('date')['item_count'].sum().asfreq('D')
print(y.isna().sum(), 'missing days'); y.plot(figsize=(12, 4), title='Daily items sold (target)')
```
💾 `B1: daily series ready`

### Phase 2: Create features
*A model can't read a date, so give it numbers that describe the date.*
- **2.1** Day of week (0–6) and day of month (1–31).
- **2.2** Month (1–12), quarter (1–4), year (matching the date range).
- **2.3** Week of year and a weekend flag (optional extras that help with weekly patterns; the flag is 1 only on Sat/Sun).
- **2.4 No feature uses the future.** Every feature must be knowable from the date alone. **Never** use the same day's or later days' sales. *Breaks:* an almost perfect score (RMSE ≈ 0) almost certainly means the target leaked into the features, so find it and remove it.

```python
X = pd.DataFrame(index=y.index)
X['dow'] = X.index.dayofweek; X['dom'] = X.index.day
X['month'] = X.index.month;   X['quarter'] = X.index.quarter; X['year'] = X.index.year
X['week'] = X.index.isocalendar().week.astype(int); X['weekend'] = (X['dow'] >= 5).astype(int)
```
💾 `B2: date features created`

### Phase 3: Split by time
- **3.1 Test = last 6 months:** find the last date, go back 6 months, and everything from there to the end is the test set (as the problem statement requires).
- **3.2 Train = everything before it** (the older and larger part).
- **3.3 Don't shuffle.** A random split lets the model peek at days next to the ones it's tested on, which makes the score look better than it is.
- **3.4** Print the first and last date of each set. They must not overlap and together must cover all days. Log the row counts.
- *Breaks:* if the 6-month test removes a whole season the train set has never seen, mention it as a limit.

```python
cut = y.index.max() - pd.DateOffset(months=6)          # → 2021-06-30
X_train, X_test = X[X.index <= cut], X[X.index > cut]
y_train, y_test = y[y.index <= cut], y[y.index > cut]
print(X_train.index.min(), X_train.index.max(), '|', X_test.index.min(), X_test.index.max())
```
💾 `B3: time-based train and test split`

### Phase 4: Train three models
Use the same train and test sets for all three, so the comparison is fair.
- **4.1 Linear regression:** the simplest model, a best straight-line relation between features and sales. It's the **baseline** every other model has to beat to be worth the extra effort.
- **4.2 Random forest:** many decision trees voting together. Default settings + a fixed random seed. No scaling needed.
- **4.3 XGBoost:** trees built one after another, each fixing the mistakes of the last. Defaults + the same seed.
- **4.4** Fit each on train and predict the test set. Store the three sets of predictions in one table next to the actual values. *Check:* each has exactly as many values as the test set and none are empty. *Breaks:* `xgboost` not found → install it. A model that predicts one constant value → check the features are numeric and not all the same.

```python
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
models = {'Linear regression': LinearRegression(),
          'Random forest': RandomForestRegressor(random_state=42),
          'XGBoost': XGBRegressor(random_state=42)}
preds = pd.DataFrame({'actual': y_test})
for name, m in models.items():
    m.fit(X_train, y_train); preds[name] = m.predict(X_test)
```
💾 `B4: three models trained`

### Phase 5: Compare with RMSE
- **5.1 RMSE per model on the test set.** RMSE (root mean square error) is the typical size of the prediction error, in the target's unit (items per day). **Smaller is better.**
- **5.2 Table:** columns *model, RMSE, RMSE as % of average daily sales*, sorted best → worst.
- **5.3 Plot actual vs predicted:** one line for actual, one per model. *Check:* say which model follows the weekly ups and downs best and which misses the peaks.

```python
from sklearn.metrics import mean_squared_error
rmse = {n: np.sqrt(mean_squared_error(preds['actual'], preds[n])) for n in models}
tbl = pd.DataFrame({'RMSE': rmse}); tbl['RMSE_%_of_avg'] = (tbl.RMSE / y_test.mean() * 100).round(1)
tbl.sort_values('RMSE')
```

**Decision: is the RMSE good enough?**

| What you see | Decision |
|---|---|
| The best model's error is a small share of average daily sales, and its chart follows the real pattern | **Yes:** go to Phase 6 |
| The best model is no better than linear regression, or the chart misses the weekly pattern | **No:** tune and retrain |

**If no:** change **one thing** at a time, then repeat 4.4 and 5.1. Either add or remove a feature (e.g. the weekend flag), or change a model setting (number of trees, tree depth, learning rate). **Stop after 3 tries** and keep the best result. Log each try in the Decisions log: what you changed and the new RMSE.
💾 `B5: RMSE comparison and decision`

### Phase 6: Forecast next year
- **6.1 Refit the best model on all the data** (train + test), so it also learns the most recent 6 months.
- **6.2 Build next year's dates with the same features:** one row per day of the next year, starting the day after the last date (2022-01-01 → 2022-12-31), with exactly the same features in the same order as in Phase 2. *Breaks:* a column-mismatch error means one feature was built differently.
- **6.3 Predict and plot with the history:** history and forecast on one chart, with a vertical line where the forecast starts. *Check:* the forecast has the same weekly rhythm and roughly the level of the last months.
- ⚠️ **Honest warning:** tree-based models can't go beyond the values they've seen, so if sales grow every year, a random forest or XGBoost forecast will look **flat on the trend**. If you use year as a feature, say so, and mention it in the limits.

```python
best = models[tbl.RMSE.idxmin()].fit(X, y)
future_idx = pd.date_range(y.index.max() + pd.Timedelta(days=1), periods=365, freq='D')
Xf = pd.DataFrame(index=future_idx)
Xf['dow'] = Xf.index.dayofweek; Xf['dom'] = Xf.index.day; Xf['month'] = Xf.index.month
Xf['quarter'] = Xf.index.quarter; Xf['year'] = Xf.index.year
Xf['week'] = Xf.index.isocalendar().week.astype(int); Xf['weekend'] = (Xf['dow'] >= 5).astype(int)
forecast = pd.Series(best.predict(Xf[X.columns]), index=future_idx, name='forecast')
ax = y.plot(figsize=(13, 4), label='history'); forecast.plot(ax=ax, label='forecast')
ax.axvline(future_idx[0], ls='--', c='grey'); ax.legend()
```
💾 `B6: forecast for next year`

### Phase 7: Report and hand off
- **7.1** Save the predictions with their dates to `partB_forecasting/outputs/forecast_next_year.csv`.
- **7.2 Which model won and why:** three lines covering the RMSE table in words, the winner, and why you think it won (e.g. *a strong weekly pattern suits trees*).
- **7.3 Limits and next steps** (shapes): only about 2–3 years of history; no holidays or promotions in the data; the forecast is the total across stores (a per-store or per-item forecast is a next step).

💾 `B7: Part B complete`

---

## 8. Finish

**F1 README** (edit `README.md` in the repo root), with sections in this order: project title + one-line goal → the problem in two sentences → **results at the top** (best model and its RMSE, the top restaurant, one sentence on next year's forecast, one chart image) → how it works (5 lines for Part A, 5 for Part B) → folder structure (section 5) → how to run (open each notebook in Colab, where to get the three CSVs, install from `requirements.txt`) → limits and next steps. *Check:* a stranger understands the project from the first screen without opening a notebook.

**F2 Final presentation:** submit a short PDF (`report/capstone3_summary.pdf`) and keep the two notebooks as proof of work. A PDF is better than a summary buried in a notebook, because people can read it in a minute.

| Slide | Content |
|---|---|
| 1 | Title and the one-line goal |
| 2 | Business problem and the three datasets |
| 3 | Data preparation: what you merged and cleaned |
| 4 | Sales patterns: weekday, month, quarter (at most one chart each) |
| 5 | Restaurants and items: the top restaurant, top items, volume vs money per day |
| 6 | Model comparison: the RMSE table and the actual-vs-predicted chart |
| 7 | Forecast for next year, and the final dashboard screenshot |
| 8 | Limits, next steps and your GitHub link |

*Each slide has one message in its title and at most one chart.*

**F3 Push to GitHub:** before the last commit, open the repo in a private browser window. *Check:* the README displays, the images show, the raw CSV folder isn't uploaded, and both notebooks open with outputs visible. *Breaks:* a notebook with no outputs was saved with outputs cleared, so rerun, save and push. "File too large" means a big CSV slipped past `.gitignore`, so remove it from tracking. Final commit: `Final: README, report, forecast and dashboard wireframe`.

**F4** Add a repo description and topics `sales-forecasting`, `time-series`, `xgboost`, `random-forest`, `eda`, `pandas`, then pin the repo.

**F5 Resume lines** (replace the brackets with real numbers)
- *Merged 3 restaurant datasets ([N] sales rows) and analysed sales by weekday, month, quarter, restaurant and item with pandas, finding [key insight].*
- *Built and compared linear regression, random forest and XGBoost forecasts on a 6-month hold-out; [best model] reached RMSE [X] ([Y]% of average daily sales); forecast next-year demand.*
- *Delivered notebooks, a summary deck and a dashboard design on GitHub: [link].*

---

## 9. Final dashboard wireframe

This is the layout of the one-page dashboard you present at the end. Build it in **Power BI, Tableau or Looker Studio** from the saved tables (`merged_sales.csv` and `forecast_next_year.csv`). The page reads top to bottom like a story: **the headline numbers, then the future, then why, then who and what.**

![Dashboard wireframe](images/dashboard_wireframe.png)
*(Vector version: [images/dashboard_wireframe.svg](images/dashboard_wireframe.svg). The chart shapes are illustrative; use your real numbers.)*

- **Page title (top left):** *Fresh Analytics: Restaurant Sales and Next-Year Forecast*. **Top right:** the data period (first and last date) and the test period used for the models.
- **Filter bar (under the title, left to right):** Restaurant (multi-select, default all), Year (multi-select), Month range, Item (search box).

**Row 1: headline cards (5 equal cards)**

| Card | Shows | Small note under the number |
|---|---|---|
| 1 | Total items sold | compared with the previous year, in % |
| 2 | Total sales amount | compared with the previous year, in % |
| 3 | Average sales per day | best weekday named |
| 4 | Top restaurant | its share of total sales, in % |
| 5 | Forecast for next 12 months | compared with the last 12 months, in % |

**Row 2: the future and the models** (one wide panel on the left, one narrow on the right)

| Panel | Content | Why it's here |
|---|---|---|
| Left (~⅔): Sales history and forecast | Line chart of daily or weekly items sold. History is a solid line, the last 6 months (test period) are shaded, and the next-year forecast continues as a dashed line with a light band around it | The main answer: where sales are heading |
| Right (~⅓): Model comparison | Three horizontal bars, one per model, showing RMSE. The best (lowest) bar is highlighted and labelled *Selected* | Shows the forecast can be trusted, and why this model was chosen |

**Row 3: when sales happen** (three equal panels): sales by **day of week** (bars Mon–Sun, best day highlighted) · sales by **month** (Jan–Dec, peak and low month labelled) · sales by **quarter**, averaged over the years (four bars, Q1–Q4).

**Row 4: where and what** (three panels)
- **Restaurant comparison:** horizontal bars of total sales per restaurant, sorted, with two small rank numbers beside each bar (rank by items sold, rank by money per day). This answers the volume-vs-money question at a glance.
- **Top 10 items:** horizontal bars of items sold, labelled with the store that sells the item most.
- **Most expensive item per restaurant:** a small table of restaurant, item, price, calories.

**Row 5: takeaways** (one strip across the page): three short sentences, each with a number, in plain language: the strongest day and its lead; the restaurant that leads in volume and whether it also leads in money; the forecast change for next year and the model behind it.

**Footer:** data source (three CSV files), method (three models, 6-month hold-out, RMSE), and one limit (e.g. *the forecast is for total sales across all restaurants*).

**How the page behaves**
- The restaurant, year, month and item filters update rows 1, 3 and 4.
- Row 2 **doesn't** change with the restaurant filter, because the forecast was built for total sales. Say so in a small note on the panel. If you later build per-restaurant forecasts, you can connect it.
- Hovering a bar or point shows the exact number.
- Use one colour for history, a second for the forecast, and one highlight colour for the best item in each chart. Keep fonts large enough to read from the back of a room.

**Check:** someone who has never seen the project can answer three questions in one minute: *which day, month and restaurant are strongest; how much will we sell next year; which model produced that number?*

> 📄 Save this section as `dashboard/dashboard_wireframe.md` in the repo (the guide's structure requires it).

---

## 10. Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| File not found when loading a CSV | wrong path or different file name | list the folder, copy the exact name (ours: `resturants.csv`) |
| All data in one column | separator isn't a comma | load again with the right separator |
| Date column behaves like text | not converted to a date type | convert it, then print the date range |
| Row count grows after a merge | duplicate ids in the items or restaurants table | remove duplicates, merge again, compare row counts |
| Item names empty after a merge | id columns have different types | convert both to the same type |
| Columns named with `_x` and `_y` suffixes | both tables had a column with the same name | rename columns before merging |
| Charts show weekdays in alphabetical order | order not set | set the Monday→Sunday order explicitly |
| Last or first year looks low | incomplete year in the data | compare only complete years, and note it |
| Volume and money rankings differ | cheap items sell in large numbers | this is a finding, not an error; explain it |
| RMSE close to zero | target leaked into the features | remove it from the inputs, check phase 2.4 |
| A model predicts one constant value | features are constant or non-numeric | check the feature columns |
| Results change on every run | no fixed random seed | set the seed in the models |
| Forecast looks flat while history rises | tree models can't extrapolate a trend | mention it as a limit; compare with linear regression |
| Column mismatch when forecasting | future features built differently from training | build them with the same steps and order |
| Notebook shows no outputs on GitHub | saved with outputs cleared | rerun all cells, save, push again |
| Push refused: file too large | a big CSV not ignored | remove it from tracking, update `.gitignore` |

---

## 11. Final checklist
- [ ] Repository has the folder structure, README, requirements and `.gitignore`
- [ ] Part A: three files loaded, inspected, outliers decided and logged
- [ ] Part A: merged table with the 8 listed columns plus sales amount, row counts checked
- [ ] Part A: charts for overall trend, weekday, month and quarter, each with an observation
- [ ] Part A: restaurant comparison by total, year, month and day
- [ ] Part A: top items, top item per store, volume vs money per day, priciest item with calories
- [ ] Part A: five numbered findings, merged table saved
- [ ] Part B: daily series, date features, no future data in features
- [ ] Part B: test set is the last 6 months, train set before it, no shuffling
- [ ] Part B: linear regression, random forest and XGBoost trained and compared by RMSE
- [ ] Part B: decision and tuning log (at most 3 tries), best model named
- [ ] Part B: next-year forecast plotted with history and saved as a CSV
- [ ] Dashboard wireframe saved in the dashboard folder
- [ ] 8-slide summary PDF in the report folder
- [ ] Pushed to GitHub and checked in a private window
- [ ] Resume lines use numbers that match your notebooks
