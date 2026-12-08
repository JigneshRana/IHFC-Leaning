# IHFC AIML Learning

Course notes, projects and capstones from the IHFC AI/ML programme.

## Capstone projects: live apps

| Capstone | What it does | Live app |
|---|---|---|
| [1. Autonomous Driving](Capstone/Capstone1_Autonomous_Driving/README.md) | YOLOv8s vehicle detection (11 classes) + Tesla fatal-crash / Autopilot analysis | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone1-autodriving.streamlit.app) |
| [2. Preserving Heritage](Capstone/Capstone2_Heritage_Tourism/README.md) | ResNet50 classifier for 10 historical structure types + tourism EDA and recommender | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone2-heritage.streamlit.app) |
| [3. Sales Forecasting](Capstone/Capstone3_Sales_Forecasting/README.md) | Restaurant sales EDA + Random Forest / XGBoost / Linear Regression forecast for 2022 | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone3-sales-forecasting.streamlit.app) |

More detail: [Capstone/README.md](Capstone/README.md).

## Get the code

**Repository:** https://github.com/JigneshRana/IHFC-Leaning

```bash
# 1. Clone the repository (default branch: Master)
git clone https://github.com/JigneshRana/IHFC-Leaning.git
cd IHFC-Leaning

# 2. Create and activate a virtual environment (Python 3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Run one of the capstone apps locally, e.g. Capstone 3
pip install -r Capstone/Capstone3_Sales_Forecasting/app/requirements.txt
streamlit run Capstone/Capstone3_Sales_Forecasting/app/streamlit_app.py
```

The app opens at http://localhost:8501. Swap the folder for `Capstone1_Autonomous_Driving` or `Capstone2_Heritage_Tourism` to run the other apps; each app has its own `requirements.txt` and ships the small model/data files it needs.

To open the notebooks instead: `pip install jupyterlab pandas numpy matplotlib seaborn scikit-learn xgboost openpyxl`, then `jupyter lab`.

**Notes**
- Many folder names contain spaces, so put paths in quotes, e.g. `cd "6. Advance Generative AI"`.
- The course datasets are **not** in the repository (size and licence). The notebooks expect them in `Capstone/Datasets/` (see each capstone's README). The Streamlit apps do not need them.
- To get the latest changes later: `git pull origin Master`.

## Other folders
- `3. IHFC AIML: Applied Data Science with Python`, `4.IHFC AIML: Machine Learning`, `5. Deep Learning Specialization`, `6. Advance Generative AI`: course notes and class material
- `Python-project1`, `Python-project2`, `project3 - SalesAnalysis`, `project4 - MarketingCampaigns`, `Project 4.1` / `4.2`, `Project5*`: course projects
