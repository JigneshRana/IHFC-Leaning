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
