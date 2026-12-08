# IHFC AIML Capstone Projects

Three end-to-end capstones. Each one has executed notebooks, saved charts, a README with results, and a step-by-step guide.

**Repository:** https://github.com/JigneshRana/IHFC-Leaning · clone it with
`git clone https://github.com/JigneshRana/IHFC-Leaning.git && cd IHFC-Leaning/Capstone`
(full setup steps in the [main README](../README.md#get-the-code)).

| # | Project | Live app | Part 1 | Part 2 |
|---|---|---|---|---|
| 1 | [Autonomous Driving](Capstone1_Autonomous_Driving/README.md) | [Open app](https://ihfc-capstone1-autodriving.streamlit.app) | YOLO vehicle detection (11 classes, boxes + labels) | Tesla fatal-crash and Autopilot analysis |
| 2 | [Preserving Heritage](Capstone2_Heritage_Tourism/README.md) | [Open app](https://ihfc-capstone2-heritage.streamlit.app) | TensorFlow transfer-learning classifier for 10 structure types | Indonesian tourism EDA + collaborative-filtering recommender |
| 3 | [Sales Forecasting](Capstone3_Sales_Forecasting/README.md) | [Open app](https://ihfc-capstone3-sales-forecasting.streamlit.app) | Restaurant sales merge + EDA + business questions | Linear Regression vs Random Forest vs XGBoost, 2022 forecast |


## Documents for each capstone
| Capstone | Results & files | Step-by-step guide | Notebooks |
|---|---|---|---|
| 1. Autonomous Driving | [README](Capstone1_Autonomous_Driving/README.md) · [file index](Capstone1_Autonomous_Driving/README.md#files-in-this-capstone) | [CAPSTONE1_GUIDE.md](Capstone1_Autonomous_Driving/CAPSTONE1_GUIDE.md) | [Part A](Capstone1_Autonomous_Driving/part_a_vehicle_detection/notebook.ipynb) · [Part B](Capstone1_Autonomous_Driving/part_b_tesla_analysis/notebook.ipynb) |
| 2. Preserving Heritage | [README](Capstone2_Heritage_Tourism/README.md) · [file index](Capstone2_Heritage_Tourism/README.md#files-in-this-capstone) | [CAPSTONE2_GUIDE.md](Capstone2_Heritage_Tourism/CAPSTONE2_GUIDE.md) · [plan](Capstone2_Heritage_Tourism/plan.md) | [Part 1](Capstone2_Heritage_Tourism/part1_structure_classification/notebook.ipynb) · [Part 2](Capstone2_Heritage_Tourism/part2_tourism_recommender/notebook.ipynb) |
| 3. Sales Forecasting | [README](Capstone3_Sales_Forecasting/README.md) · [file index](Capstone3_Sales_Forecasting/README.md#files-in-this-capstone) | [CAPSTONE3_GUIDE.md](Capstone3_Sales_Forecasting/CAPSTONE3_GUIDE.md) | [Part A](Capstone3_Sales_Forecasting/partA_prep_and_eda/notebook.ipynb) · [Part B](Capstone3_Sales_Forecasting/partB_forecasting/notebook.ipynb) |

**Data:** the course datasets are kept locally in `Capstone/Datasets/` and are not committed.
- The pandas notebooks run locally and read the data from there.
- The two GPU notebooks (Capstone 1 Part 1, Capstone 2 Part 1) were run on Google Colab with a T4 GPU. They take the data as `capstoneN_images.zip`, uploaded to `/content`; the upload may be split into `.partNN` pieces, which the notebook joins automatically.
- Setting `SMOKE=1` runs a tiny CPU version of a GPU notebook as a pipeline test.

**Live apps (Streamlit Community Cloud):** each capstone has an interactive app in its `app/` folder (`streamlit_app.py`, `requirements.txt`, small model/data files in `app/assets/`).
Run one locally with `pip install -r <capstone>/app/requirements.txt` and then `streamlit run <capstone>/app/streamlit_app.py`.
On the free tier Streamlit sleeps an app after 12 hours without visitors. The [keep-awake GitHub Action](../.github/workflows/keep-streamlit-awake.yml) visits all three apps every 6 hours so they stay awake; if one is asleep anyway, opening the link wakes it in about a minute.
