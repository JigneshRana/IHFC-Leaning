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

**Data:** the course datasets are kept locally in `Capstone/Datasets/` and are not committed.
- The pandas notebooks run locally and read the data from there.
- The two GPU notebooks (Capstone 1 Part 1, Capstone 2 Part 1) were run on Google Colab with a T4 GPU. They take the data as `capstoneN_images.zip`, uploaded to `/content`; the upload may be split into `.partNN` pieces, which the notebook joins automatically.
- Setting `SMOKE=1` runs a tiny CPU version of a GPU notebook as a pipeline test.

**Live apps (Streamlit Community Cloud):** each capstone has an interactive app in its `app/` folder (`streamlit_app.py`, `requirements.txt`, small model/data files in `app/assets/`).
Run one locally with `pip install -r <capstone>/app/requirements.txt` and then `streamlit run <capstone>/app/streamlit_app.py`.
On the free tier an app sleeps after a few days without visitors; opening the link wakes it up in about a minute.
