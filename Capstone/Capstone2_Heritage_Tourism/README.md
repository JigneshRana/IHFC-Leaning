# Capstone 2: Preserving Heritage: Enhancing Tourism with AI

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ihfc-capstone2-heritage.streamlit.app)

**Live app:** https://ihfc-capstone2-heritage.streamlit.app – classify a photo of a historical structure with the ResNet50 model, explore the Indonesian tourism data, and get place recommendations.

A heritage agency wants to (1) automatically recognise the **type of historical structure** in a photo, to catalogue and monitor monuments, and (2) understand tourists and **recommend places** to visit.
Part 1 is a TensorFlow transfer-learning image classifier. Part 2 is an EDA of Indonesian tourism data plus a collaborative-filtering recommender.

## Results

### Part 1: Structure classifier ([notebook](part1_structure_classification/notebook.ipynb))
| Step | Result |
|---|---|
| Data | 10 classes; 10,235 training images (8,188 train / 2,047 validation) and 1,473 test images. Class imbalance is 4.7×, handled with class weights |
| Backbone comparison (3 epochs, same subset) | **ResNet50 95.2%** val, MobileNetV2 93.2%, VGG16 93.0%. All convolutional layers frozen |
| Head | GlobalAvgPool → Dense(256, ReLU) → Dropout(0.4) → Dense(128, ReLU) → Dropout(0.2) → Dense(10, softmax); Adam, categorical cross-entropy |
| Custom callback | `StopAtValAccuracy`: at 95% it stopped after epoch 1, so the target was raised to 97.5% to get learning curves. `EarlyStopping` restores the best weights |
| Without augmentation | Best val 95.75%. Mild overfitting after epoch 1: train accuracy keeps rising while val loss never improves |
| With augmentation (flip, rotate, zoom, shift, contrast) | Best val 95.8%. Train stays below val the whole time, so **no overfitting** |
| **Test accuracy** | **92.9%** (no augmentation) / **92.8%** (augmentation); macro F1 0.91 |
| Hardest class / confusions | **apse** (recall 0.70); bell_tower ↔ dome(outer) ↔ apse (exterior church views) |

![Accuracy curves](part1_structure_classification/outputs/accuracy_loss_curves.png)

### Part 2: Tourism EDA + recommender ([notebook](part2_tourism_recommender/notebook.ipynb))
| Question | Answer |
|---|---|
| Who rates places? | 300 tourists aged **18–40** (median 29), spread evenly over 20–40 |
| Where are they from? | Mostly **West Java** (116 of 300); top home city **Bekasi** (39) |
| Categories of spots | 6: recreation parks (*Taman Hiburan*, 135), culture (*Budaya*, 117), nature reserves (*Cagar Alam*, 106), marine (*Bahari*, 47), worship (17), shopping (15) |
| What each city suits | Bandung and Semarang → **nature**; Jakarta and Surabaya → **culture/history**; Yogyakarta → **recreation parks + beaches** |
| Best city for nature lovers | **Yogyakarta** (57 nature/marine places, highest user rating among them), then Bandung (54) |
| Most loved spot | **Keraton Surabaya** (avg 3.94 from 28 ratings; places with fewer than 19 ratings excluded) |
| City with most-loved spots | **Bandung** (18 of the top 50); Yogyakarta has the highest average rating |
| Category users like most | **Taman Hiburan** (recreation parks): best average rating *and* most ratings |
| Recommender | Item-based collaborative filtering (cosine similarity on a mean-centred 300×437 user × place matrix). `recommend('Monumen Nasional')` returns 5 similar places, with an optional `same_city=True` filter |

**Honest note on the recommender:**
- In a leak-free hold-out test it finds a hidden liked place in its top 20 only slightly more often than random (0.06 vs 0.04).
- Ratings in this dataset are near-uniform (1–5), and almost every tourist rated places in all five cities, which looks like synthetic data with little taste signal.
- The method is built and checked correctly; its usefulness depends on real visit data.

## Files in this capstone

Back to: [Capstones overview](../README.md) · [Main README](../../README.md)

### Guides and plans
| Document | What it covers |
|---|---|
| [Step-by-step guide](CAPSTONE2_GUIDE.md) | Problem statement, data gotchas, flowcharts, every step with checks, troubleshooting |
| [Plan](plan.md) | Original project plan with verified data facts |

**Jump into the guide:** [1. Problem statement](CAPSTONE2_GUIDE.md#1-problem-statement) · [2. Our data: verified facts and gotchas](CAPSTONE2_GUIDE.md#2-our-data-verified-facts-and-gotchas) · [3. Flowcharts](CAPSTONE2_GUIDE.md#3-flowcharts) · [4. Goal, rules, debugging, time plan](CAPSTONE2_GUIDE.md#4-goal-rules-debugging-time-plan) · [5. Project structure (Stage 0)](CAPSTONE2_GUIDE.md#5-project-structure-stage-0) · [6. Part 1: Structure image classification](CAPSTONE2_GUIDE.md#6-part-1-structure-image-classification) · [7. Part 2: Tourism EDA and recommender](CAPSTONE2_GUIDE.md#7-part-2-tourism-eda-and-recommender) · [8. Finish](CAPSTONE2_GUIDE.md#8-finish) · [9. Troubleshooting](CAPSTONE2_GUIDE.md#9-troubleshooting) · [10. Final checklist](CAPSTONE2_GUIDE.md#10-final-checklist)

### Notebooks and outputs

**Part 1: structure classification (TensorFlow, run on Colab T4)**: [notebook.ipynb](part1_structure_classification/notebook.ipynb)

- Charts: [Accuracy loss curves](part1_structure_classification/outputs/accuracy_loss_curves.png) · [Augmentation examples](part1_structure_classification/outputs/augmentation_examples.png) · [Class counts](part1_structure_classification/outputs/class_counts.png) · [Confusion matrix](part1_structure_classification/outputs/confusion_matrix.png) · [Sample predictions](part1_structure_classification/outputs/sample_predictions.png) · [Samples per class](part1_structure_classification/outputs/samples_per_class.png)
- [backbone_comparison.csv](part1_structure_classification/outputs/backbone_comparison.csv): ResNet50 vs MobileNetV2 vs VGG16 validation accuracy
- [classification_report.txt](part1_structure_classification/outputs/classification_report.txt): Per-class precision / recall / F1 on the test set
- [history_aug.json](part1_structure_classification/outputs/history_aug.json): Training history with augmentation
- [history_plain.json](part1_structure_classification/outputs/history_plain.json): Training history without augmentation
- [summary.json](part1_structure_classification/outputs/summary.json): Key numbers from the notebook run
- [with_vs_without_augmentation.csv](part1_structure_classification/outputs/with_vs_without_augmentation.csv): Effect of augmentation on accuracy

**Part 2: tourism EDA + recommender**: [notebook.ipynb](part2_tourism_recommender/notebook.ipynb)

- Charts: [Age distribution](part2_tourism_recommender/outputs/age_distribution.png) · [Category liking](part2_tourism_recommender/outputs/category_liking.png) · [City category heatmap](part2_tourism_recommender/outputs/city_category_heatmap.png) · [City most loved](part2_tourism_recommender/outputs/city_most_loved.png) · [Nature places per city](part2_tourism_recommender/outputs/nature_places_per_city.png) · [Outlier boxplots](part2_tourism_recommender/outputs/outlier_boxplots.png) · [Places per category](part2_tourism_recommender/outputs/places_per_category.png) · [Price time rating spread](part2_tourism_recommender/outputs/price_time_rating_spread.png) · [Ratings per user and age](part2_tourism_recommender/outputs/ratings_per_user_and_age.png) · [Top 10 loved spots](part2_tourism_recommender/outputs/top10_loved_spots.png) · [Tourist origins](part2_tourism_recommender/outputs/tourist_origins.png)

### Live app
Structure classifier, tourism explorer, recommender: **https://ihfc-capstone2-heritage.streamlit.app**

| File | Purpose |
|---|---|
| [app/streamlit_app.py](app/streamlit_app.py) | The Streamlit app |
| [app/requirements.txt](app/requirements.txt) | Pinned package versions used on Streamlit Cloud |
| [app/assets/resnet50_head.keras](app/assets/resnet50_head.keras) | Trained classification head (on top of ImageNet ResNet50) |
| [app/assets/model_info.json](app/assets/model_info.json) | Class names and the app model's accuracy |
| [app/assets/places_clean.csv](app/assets/places_clean.csv) | Cleaned places |
| [app/assets/ratings_clean.csv](app/assets/ratings_clean.csv) | Cleaned ratings |
| [app/assets/users_clean.csv](app/assets/users_clean.csv) | Cleaned users |

### Images
[Flowchart part1 original](images/flowchart_part1_original.png) · [Flowchart part2 original](images/flowchart_part2_original.png)

## Structure
```
Capstone2_Heritage_Tourism/
├── part1_structure_classification/  notebook.ipynb (run on Colab T4), outputs/ (curves, confusion matrix, predictions, metrics)
├── part2_tourism_recommender/       notebook.ipynb, outputs/ (charts), data/clean/ (not committed)
├── images/                          flowcharts
└── CAPSTONE2_GUIDE.md               step-by-step guide
```

## How to run
- **Part 1:** open the notebook in Colab, select a T4 GPU, upload `capstone2_images.zip` (or its `.partNN` pieces) to `/content`, then Run all.
- **Part 2:** runs locally (`pandas scikit-learn seaborn openpyxl`) and reads `../../Datasets/Capstone 2/Part 2/`.

## Data quality issues found
- The training folder is named `Stuctures_Dataset` (typo).
- Three test files cannot be decoded: an HTML page saved as `.jpg` and two broken JPEGs. They are excluded through a symlinked copy, so the originals are not modified.
- There is a stray `.bat` file in the test folder.
- The places file is `.xlsx`, not `.csv`. It has 2 junk columns, and 403 repeated (user, place) ratings were averaged.
