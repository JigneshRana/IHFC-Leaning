# IHFC AIML Capstone Projects

Three end-to-end capstones. Each one has executed notebooks, saved charts, a README with results, and a step-by-step guide.

| # | Project | Part 1 | Part 2 |
|---|---|---|---|
| 1 | [Autonomous Driving](Capstone1_Autonomous_Driving/README.md) | YOLO vehicle detection (11 classes, boxes + labels) | Tesla fatal-crash and Autopilot analysis |
| 2 | [Preserving Heritage](Capstone2_Heritage_Tourism/README.md) | TensorFlow transfer-learning classifier for 10 structure types | Indonesian tourism EDA + collaborative-filtering recommender |
| 3 | [Sales Forecasting](Capstone3_Sales_Forecasting/README.md) | Restaurant sales merge + EDA + business questions | Linear Regression vs Random Forest vs XGBoost, 2022 forecast |

**Data:** the course datasets are kept locally in `Capstone/Datasets/` and are not committed.
- The pandas notebooks run locally and read the data from there.
- The two GPU notebooks (Capstone 1 Part 1, Capstone 2 Part 1) were run on Google Colab with a T4 GPU. They take the data as `capstoneN_images.zip`, uploaded to `/content`; the upload may be split into `.partNN` pieces, which the notebook joins automatically.
- Setting `SMOKE=1` runs a tiny CPU version of a GPU notebook as a pipeline test.
