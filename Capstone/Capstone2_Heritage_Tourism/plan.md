# Capstone 2 — Preserving Heritage: Enhancing Tourism with AI

> **Goal:** Two linked deliverables for a government tourism agency:
> - **Part 1 (Deep Learning):** A TensorFlow transfer-learning CNN that classifies images of historical structures into 10 architectural categories.
> - **Part 2 (Data Science):** EDA of Indonesian tourism data plus a **collaborative-filtering recommender** that suggests places to visit, given a place name.

---

## 0. Project Facts (verified from the data)

### Part 1 — Images (`Datasets/Capstone 2/Part 1/dataset_hist_structures 2/dataset_hist_structures/`)

| Item | Value |
|------|-------|
| Train folder | `Stuctures_Dataset/` (note the typo "Stuctures" in the folder name) |
| Test folder | `Dataset_test/Dataset_test_original_1478/` |
| Classes (10) | altar, apse, bell_tower, column, dome(inner), dome(outer), flying_buttress, gargoyle, stained_glass, vault |
| Train images | **10,235** |
| Test images | **1,477** |
| Size on disk | ~158 MB |
| Ignore | `__MACOSX/` (zip junk) |

**Class imbalance (train):** column 1,919 · gargoyle 1,571 · dome(outer) 1,177 · vault 1,110 · bell_tower 1,059 · stained_glass 1,033 · altar 829 · dome(inner) 616 · apse 514 · flying_buttress 407. Largest to smallest is about **4.7 : 1**, so also report per-class metrics and consider `class_weight`.

> ⚠️ Folder names contain `(` `)`. They work with `image_dataset_from_directory`, but quote the paths in shell commands.

### Part 2 — Tabular (`Datasets/Capstone 2/Part 2/`)

| File | Rows | Columns | Notes |
|------|------|---------|-------|
| `user.csv` | 300 users | User_Id, Location, Age | Location is "City, Province" (top provinces: Jawa Barat 116, DKI Jakarta 46, Jawa Tengah 43) |
| `tourism_with_id.xlsx` | 437 places | Place_Id, Place_Name, Description, Category, City, Price, Rating, Time_Minutes, Coordinate, Lat, Long (+2 extra columns, sheet range A:M) | The brief calls it a `.csv`, but the file supplied is **.xlsx**. Drop the extra unnamed columns. Descriptions are in Indonesian. |
| `tourism_rating.csv` | 10,000 ratings | User_Id, Place_Id, Place_Ratings | Ratings 1–5, roughly uniform (~2,000 each). Check for duplicate (user, place) pairs. |

---

## 1. End-to-End Flow (both parts)

```mermaid
flowchart TD
    S([Start]) --> ENV[Phase 0<br/>Environment setup<br/>TF, OpenCV, pandas, sklearn]
    ENV --> P1{{Part 1: Deep Learning}}
    ENV --> P2{{Part 2: Data Science}}

    P1 --> A1[Load & count images per class]
    A1 --> A2[Plot 8–10 samples per class<br/>OpenCV]
    A2 --> A3[Choose backbone<br/>e.g. EfficientNetB0 / MobileNetV2 / ResNet50]
    A3 --> A4[Freeze conv base<br/>+ Dense + Dropout head]
    A4 --> A5[Compile<br/>Adam · categorical CE · accuracy]
    A5 --> A6[Custom callback<br/>stop at target val_acc]
    A6 --> A7[Train WITHOUT augmentation]
    A7 --> A8[Train WITH augmentation]
    A8 --> A9[Plot acc/loss vs epoch<br/>check overfitting]
    A9 --> A10[Evaluate on test set<br/>confusion matrix, per-class report]
    A10 --> M1[(models/best_model.keras)]

    P2 --> B1[Load 3 datasets<br/>missing values, duplicates, anomalies]
    B1 --> B2[User EDA<br/>age distribution, home locations]
    B2 --> B3[Place EDA<br/>categories, city vs category,<br/>best city for nature]
    B3 --> B4[Merge ratings + places + users]
    B4 --> B5[Most-loved spots & city<br/>favourite category]
    B5 --> B6[Collaborative filtering<br/>item–item similarity]
    B6 --> B7[recommend place_name → top-N places]
    B7 --> M2[(outputs/reports)]

    M1 --> R[Final report & conclusions]
    M2 --> R
    R --> E([End])
```

---

## 2. Part 1 — Detailed Flow

```mermaid
flowchart LR
    D[(Stuctures_Dataset<br/>10,235 imgs)] --> SPLIT[image_dataset_from_directory<br/>validation_split=0.2, seed=42]
    SPLIT --> TR[train ds]
    SPLIT --> VA[val ds]
    T[(Dataset_test<br/>1,477 imgs)] --> TE[test ds<br/>held out until the end]

    TR --> PRE[resize 224×224<br/>backbone preprocess_input<br/>cache · prefetch]
    VA --> PRE
    PRE --> BASE[Pretrained backbone<br/>ImageNet weights<br/>trainable=False]
    BASE --> HEAD[GlobalAveragePooling<br/>Dense 256 relu → Dropout 0.4<br/>Dense 10 softmax]
    HEAD --> RUN1[Run 1: no augmentation]
    HEAD --> AUG[RandomFlip · RandomRotation<br/>RandomZoom · RandomContrast]
    AUG --> RUN2[Run 2: with augmentation]
    RUN1 --> CMP[Compare curves<br/>& val accuracy]
    RUN2 --> CMP
    CMP --> FT[Optional: unfreeze top N layers<br/>low LR fine-tune]
    FT --> EVAL[Test-set evaluation]
```

| Task # (from brief) | What to do | Notebook section |
|---|---|---|
| 1 | Plot 8–10 sample images per class (OpenCV `cv2.imread` + `cvtColor` BGR→RGB) | 2. Visual EDA |
| 2 | Compare 2–3 backbones briefly (a few epochs each) and pick the best | 3. Backbone selection |
| 3 | Load ImageNet weights, freeze all conv layers | 4. Transfer learning setup |
| 4 | New head: Dense + activation + Dropout (these are hyperparameters, so tune them) | 4. |
| 5 | Compile: `Adam(1e-3)`, `categorical_crossentropy` (or sparse), `accuracy` | 5. |
| 6 | `class StopAtValAcc(tf.keras.callbacks.Callback)` that stops at e.g. val_acc ≥ 0.90; also use `EarlyStopping` + `ModelCheckpoint` | 5. |
| 7 | Count train/test samples per class (table + bar chart) | 1. Data setup |
| 8 | Train without augmentation, monitor val_acc | 6. |
| 10 | Train with augmentation, monitor val_acc | 7. |
| 12 | Plot train vs val accuracy (and loss) per epoch for both runs | 8. |
| extra | Test-set accuracy, confusion matrix, classification report | 9. |

**Compute note:** run this in Colab with a GPU (same approach as Project 5.1). Upload the zip to Drive and unzip it into `/content`.

---

## 3. Part 2 — Detailed Flow

```mermaid
flowchart LR
    U[(user.csv)] --> CL[Clean<br/>nulls, dupes, age outliers,<br/>split Location → city/province]
    P[(tourism_with_id.xlsx)] --> CL2[Clean<br/>drop unnamed cols,<br/>check Price/Rating/Time ranges]
    R[(tourism_rating.csv)] --> CL3[Clean<br/>dupe user–place pairs → mean,<br/>ratings within 1–5]
    CL --> EDA1[User EDA]
    CL2 --> EDA2[Place EDA]
    CL3 --> MERGE[Merge on Place_Id, User_Id]
    CL2 --> MERGE
    CL --> MERGE
    MERGE --> EDA3[Most-loved spots / city / category]
    MERGE --> PIV[User × Place pivot matrix]
    PIV --> SIM[Item–item cosine similarity<br/>or KNN cosine]
    SIM --> REC["recommend('Monumen Nasional', n=5)"]
```

| Task # | Question / step | Approach |
|---|---|---|
| 1 | Missing values, duplicates, anomalies | `.isna().sum()`, `.duplicated()`, range checks, drop unnamed cols |
| 2.I | Age distribution of raters | histogram + boxplot (join ratings → users) |
| 2.I | Where tourists come from | value_counts of Location / province, bar chart |
| 3.I | Categories of spots | `Category.value_counts()` |
| 3.II | What each city is famous for | `crosstab(City, Category)` heatmap |
| 3.III | Best city for nature lovers | filter the nature category (check the actual values first; likely `'Cagar Alam'` = nature reserve); count + mean rating per city |
| 4 | Combined dataset | `ratings.merge(places).merge(users)` |
| 5.I | Most-loved spots; city with most loved spots | mean rating with a minimum rating count, top-N; group by city |
| 5.II | Favourite category | mean rating / count by Category |
| 6 | Collaborative filtering recommender | pivot User×Place (fill 0) → cosine similarity between places → top-N similar places for a given `Place_Name`. Optional: compare with `NearestNeighbors(metric='cosine')` or SVD via `surprise`, and evaluate with RMSE on a train/test split |

---

## 4. Folder Structure

```
Capstone/
├── 1736858963_capstone2problemstatement.pdf      # brief
├── Datasets/Capstone 2/                          # ORIGINAL data (read-only, not copied)
│   ├── Part 1/dataset_hist_structures 2/...
│   └── Part 2/{user.csv, tourism_with_id.xlsx, tourism_rating.csv}
└── Capstone2_Heritage_Tourism/                   # ← working project
    ├── plan.md                                   # this file
    ├── README.md                                 # summary + results (fill in at the end)
    ├── data/
    │   ├── raw/                                  # (optional) local copies / Colab unzip target
    │   └── processed/                            # merged_tourism.csv, cleaned files
    ├── notebooks/
    │   ├── 01_part1_structure_classification.ipynb
    │   └── 02_part2_tourism_eda_recommender.ipynb
    ├── src/                                      # optional reusable helpers
    │   ├── config.py                             # paths, IMG_SIZE, BATCH, SEED
    │   ├── recommender.py                        # recommend(place_name, n)
    │   └── plots.py
    ├── models/                                   # best_model.keras, history.json
    ├── outputs/
    │   ├── figures/                              # samples grid, curves, confusion matrix, EDA charts
    │   └── reports/                              # classification_report.txt, insights
    └── docs/
        ├── explanation.md                        # concept explanations (like Project 5.1)
        └── observations.md                       # run-by-run results (no-aug vs aug, backbones)
```

---

## 5. Suggested Work Order (milestones)

| # | Milestone | Output |
|---|-----------|--------|
| 1 | Colab env + data loading, class counts | counts table/chart |
| 2 | Sample-image grid (Task 1) | `figures/samples_grid.png` |
| 3 | Backbone comparison (3 epochs each) | short table in `observations.md` |
| 4 | Run 1, no augmentation | curves + val_acc |
| 5 | Run 2, with augmentation (+ optional fine-tune) | curves, best model saved |
| 6 | Test evaluation | confusion matrix, report |
| 7 | Part 2 cleaning + EDA (Tasks 1–5) | charts + written answers |
| 8 | Recommender + demo for 3 place names | sample outputs |
| 9 | README with results and conclusions | final submission |

---

## 6. Risks & Gotchas

- **Typo in folder name** `Stuctures_Dataset`, so hard-code it exactly.
- **`__MACOSX`** folder and `._*` files can break loaders, so exclude them.
- **Test set leakage:** don't use `Dataset_test` as validation during tuning. Use a split of the train set instead.
- **Imbalance:** accuracy alone can mislead, so check per-class recall (e.g. flying_buttress, apse).
- **Augmentation slows training:** set epochs / steps to match the GPU (the brief says so explicitly).
- **Part 2 file is xlsx:** use `pd.read_excel` (needs `openpyxl`).
- **Sparse rating matrix:** 300 users × 437 places with 10k ratings is about 7.6% dense, which is fine for item-item CF. Apply a minimum-count threshold when picking "most loved" spots.
