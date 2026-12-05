# Capstone 2: Preserving Heritage: Enhancing Tourism with AI

> **One file with everything for Capstone 2:** the problem statement, facts checked against our data, both flowcharts, the project structure and the full step-by-step guide.
> Sources: the course problem statement PDF, plus the 3 linked artifacts from *"START HERE: Capstone Artifact Links"*:
> - Part 1 flowchart: https://claude.ai/artifact/HXHaKVddM8XHuayM9QwMwL
> - Part 2 flowchart: https://claude.ai/artifact/NuPdFqnDYcB939oSnC2Lh6
> - Project structure + step-by-step guide: https://claude.ai/artifact/1gAP6VfDuECQ6EaC5wcciu
>
> My earlier planning notes are in [plan.md](plan.md). **This file supersedes them** wherever they differ.

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Our data: verified facts and gotchas](#2-our-data-verified-facts-and-gotchas)
3. [Flowcharts](#3-flowcharts)
4. [Goal, rules, debugging, time plan](#4-goal-rules-debugging-time-plan)
5. [Project structure (Stage 0)](#5-project-structure-stage-0)
6. [Part 1: Structure image classification (phases 1–7)](#6-part-1-structure-image-classification)
7. [Part 2: Tourism EDA and recommender (phases 1–8)](#7-part-2-tourism-eda-and-recommender)
8. [Finish: README, deck, GitHub, resume](#8-finish)
9. [Troubleshooting](#9-troubleshooting)
10. [Final checklist](#10-final-checklist)

---

## 1. Problem statement

A government agency wants to use ML to **monitor the condition of centuries-old historical structures** (and report maintenance needs), and to **understand tourists** so it can promote tourism with a recommendation engine.

| | Part 1 | Part 2 |
|---|---|---|
| **Objective** | XYZ Pvt. Ltd. builds an intelligent, automated **TensorFlow** model that **predicts the category of a structure in an image** | **EDA** of tourism data + a **recommendation engine** that helps tourists visit places of interest |
| **Data** | `Structures_dataset.zip` (train) + `dataset_test` (test) | `user.csv`, `tourism_with_id`, `tourism_rating.csv` |
| **Type** | Transfer-learning CNN image classifier | Pandas EDA + collaborative filtering |

**Part 1 tasks (from the brief):**
1. Plot 8–10 sample images from each class (hint: OpenCV).
2. Choose a CNN architecture, set it up for transfer learning, and load pre-trained weights. Pick the one that performs best on this dataset.
3. Use transfer learning: load pre-trained CNN weights and **freeze all convolutional layers**.
4. Modify the top: add dense layers with an activation, plus **dropout** for regularization. These are hyperparameters to tune.
5. Compile with the right optimizer, loss and metric.
6. Write a **custom callback class** that stops training once validation accuracy reaches a chosen value.
7. Set up the train and test directories, and review the number of images per class.
8. Train **without augmentation**, monitoring validation accuracy.
9. Train **with augmentation**, monitoring validation accuracy. Choose epochs, steps per epoch and validation steps to suit the machine.
10. Plot training and validation accuracy against epoch to see whether the model overfits.

**Part 2 tasks (from the brief):**
1. Import all datasets; check missing values and duplicates; remove anomalies.
2. The users who give ratings: age distribution; where most tourists come from.
3. Places: the categories of tourist spots; what each location is most famous or suitable for; the best city for a nature enthusiast.
4. Create combined data of places and their user ratings.
5. The spots tourists love most, and the city with the most-loved spots; the category users like most.
6. Build a **collaborative filtering** model that recommends other places to visit from the current place name.

---

## 2. Our data: verified facts and gotchas

> I checked these against `Capstone/Datasets/Capstone 2/`. They are **not** in the guide.

### Part 1: images (`Part 1/dataset_hist_structures 2/dataset_hist_structures/`)

| Item | Value |
|---|---|
| Train folder | `Stuctures_Dataset/` ⚠️ **typo: "Stuctures"**, so hard-code it exactly (the guide writes `Structures_dataset`) |
| Test folder | `Dataset_test/Dataset_test_original_1478/` **with one subfolder per class** ✅, so test accuracy can be computed |
| Classes (10) | altar, apse, bell_tower, column, dome(inner), dome(outer), flying_buttress, gargoyle, stained_glass, vault |
| Train / test images | **10,235 / 1,477** |
| Junk | `__MACOSX/` from the zip; ignore or delete it |

| Class | Train | Test | | Class | Train | Test |
|---|---|---|---|---|---|---|
| column | 1,919 | 210 | | stained_glass | 1,033 | 163 |
| gargoyle | 1,571 | 240 | | altar | 829 | 140 |
| dome(outer) | 1,177 | 168 | | dome(inner) | 616 | 86 |
| vault | 1,110 | 164 | | apse | 514 | 57 |
| bell_tower | 1,059 | 171 | | flying_buttress | 407 | 78 |

The largest class is about **4.7×** the smallest. Read per-class recall (apse, flying_buttress) and consider `class_weight`.
Folder names contain `(` `)`. Keras handles them fine, but quote the paths in shell commands.

```python
TRAIN_DIR = 'part1_structure_classification/data/dataset_hist_structures/Stuctures_Dataset'
TEST_DIR  = 'part1_structure_classification/data/dataset_hist_structures/Dataset_test/Dataset_test_original_1478'
```

### Part 2: tables (`Part 2/`)

| File | Rows | Columns | Gotchas |
|---|---|---|---|
| `user.csv` | 300 users | User_Id, Location, Age | Location is `"City, Province"` (top provinces: Jawa Barat 116, DKI Jakarta 46, Jawa Tengah 43). Split it on `,` |
| `tourism_with_id.xlsx` | 437 places | Place_Id, Place_Name, Description, Category, City, Price, Rating, Time_Minutes, Coordinate, Lat, Long + **2 extra unnamed columns** | ⚠️ It's **.xlsx**, not the `tourisim_with_id.csv` the guide names, so use `pd.read_excel(...)` (needs `openpyxl`). Descriptions are in Indonesian |
| `tourism_rating.csv` | 10,000 ratings | User_Id, Place_Id, Place_Ratings | Ratings 1–5, roughly uniform (~2,000 each). Check for duplicate (user, place) pairs |

⚠️ **The guide's business question says "places across India", but this data is from Indonesia** (its five largest cities: Jakarta, Yogyakarta, Bandung, Semarang, Surabaya). Write "Indonesia" in the notebook.
Matrix density: 10,000 / (300 × 437) ≈ **7.6%**, which is fine for item–item collaborative filtering.

---

## 3. Flowcharts

### 3.1 Part 1: structure image classification

![Part 1 flowchart (original)](images/flowchart_part1_original.png)

```mermaid
flowchart LR
    classDef setup fill:#4a90e2,color:#fff
    classDef build fill:#5cb85c,color:#fff
    classDef dec fill:#f0a030,color:#fff
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb

    P1[1 Project setup]:::setup --> P2[2 Load and explore data]:::setup --> P3[3 Choose the backbone]:::build --> P4[4 Build and compile the model]:::build --> P5[5 Train without augmentation]:::build --> P6[6 Train with augmentation]:::build --> D{Overfitting?}:::dec
    D -- No --> P7[7 Evaluate and wrap up]:::build
    D -- "Yes: tune and retrain" --> P4

    P1 --- a1[Create parent folder and child folders]:::task --- a2[Pick runtime: Colab GPU or local]:::task --- a3[Install TensorFlow and other libraries]:::task --- a4[Fix random seed, check TF version]:::task
    P2 --- b1[Unzip training set and test set]:::task --- b2[Set train/test folders, count images per class]:::task --- b3[Plot 8-10 samples per class with OpenCV]:::task --- b4[Check image sizes, corrupt files, class balance]:::task
    P3 --- c1[Shortlist CNNs: MobileNetV2, ResNet50, VGG16]:::task --- c2[Compare them on a small subset]:::task --- c3[Load pretrained weights, top layers removed]:::task --- c4[Freeze all convolutional layers]:::task
    P4 --- d1[Add dense layers with an activation]:::task --- d2[Add dropout for regularization]:::task --- d3[Compile: optimizer, loss, metric]:::task --- d4[Callback: stop at target val accuracy]:::task
    P5 --- e1[Train/test pipelines, rescale only]:::task --- e2[Choose epochs, steps per epoch, val steps]:::task --- e3[Train and watch val accuracy]:::task --- e4[Save the training history]:::task
    P6 --- f1[Add augmentation: flip, rotate, zoom, shift]:::task --- f2[Train with same settings and callback]:::task --- f3[Plot train & val accuracy per epoch]:::task --- f4[Find the epoch where overfitting starts]:::task
    P7 --- g1[Evaluate best model on test set]:::task --- g2[Compare with vs without augmentation]:::task --- g3[Predict category for new sample images]:::task --- g4[Save the model, summarize findings]:::task
```

> *Overfitting:* training accuracy keeps rising while validation accuracy stays flat or falls.

### 3.2 Part 2: tourism EDA and recommender

![Part 2 flowchart (original)](images/flowchart_part2_original.png)

```mermaid
flowchart LR
    classDef prep fill:#4a90e2,color:#fff
    classDef ana fill:#5cb85c,color:#fff
    classDef rep fill:#9b7fe6,color:#fff
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb

    Q1[1 Frame the problem]:::prep --> Q2[2 Inspect the data]:::prep --> Q3[3 Clean the data]:::prep --> Q4[4 Explore the tourists]:::ana --> Q5[5 Explore the places]:::ana --> Q6[6 Combine and rank]:::ana --> Q7[7 Build the recommender]:::rep --> Q8[8 Insights and report]:::rep

    Q1 --- t11[Restate goal: EDA plus a recommender]:::task --- t12[List every question the slides ask]:::task --- t13[Pick a table or chart for each answer]:::task --- t14[Open notebook; import pandas, numpy, seaborn]:::task
    Q2 --- t21[Load the three CSVs: users, places, ratings]:::task --- t22[Check shape, column names, dtypes]:::task --- t23[Count missing values in each table]:::task --- t24[Count duplicate rows in each table]:::task
    Q3 --- t31[Remove anomalies: impossible ages or ratings]:::task --- t32[Handle missing values, remove duplicates]:::task --- t33[Drop empty or unused columns]:::task --- t34[Check ids match across the three tables]:::task
    Q4 --- t41[Plot age distribution of rating users]:::task --- t42[Find where most tourists come from]:::task --- t43[Count ratings given per user]:::task --- t44[Chart each result with labelled bars]:::task
    Q5 --- t51[List the categories of tourist spots]:::task --- t52[Find what each city is best suited for]:::task --- t53[Pick the best city for a nature enthusiast]:::task --- t54[Check spread of price, time and rating]:::task
    Q6 --- t61[Merge ratings with place details and users]:::task --- t62[Check row counts before and after merging]:::task --- t63[Rank most loved spots and the best city]:::task --- t64[Find which category users like most]:::task
    Q7 --- t71[Build the user-by-place rating matrix]:::task --- t72[Fit a collaborative filtering model]:::task --- t73[Function: place name in, top places out]:::task --- t74[Test it on three known places]:::task
    Q8 --- t81[Write one finding for each question]:::task --- t82[Describe the recommender and its limits]:::task --- t83[Say what it means for tourism marketing]:::task --- t84[Save the notebook and the clean CSVs]:::task
```

> Part 2 is a table analysis plus a recommender. It needs no output from the Part 1 image model; the two parts share only the heritage and tourism theme.

### 3.3 How the two parts fit together

```mermaid
flowchart TD
    S([Start]) --> S0[Stage 0: repo + folders]
    S0 --> P1{{Part 1: TensorFlow CNN}}
    S0 --> P2{{Part 2: EDA + recommender}}
    P1 --> M1[(structure_classifier.keras<br/>curves, confusion matrix, predictions)]
    P2 --> M2[(master.csv, charts,<br/>recommend function)]
    M1 --> F[Finish: README + 8-slide PDF + GitHub + resume]
    M2 --> F
    F --> E([Done])
```

---

## 4. Goal, rules, debugging, time plan

**End goal**

| Part | Objective | What you'll have at the end |
|---|---|---|
| Part 1 | An intelligent, automated TensorFlow model that predicts the category of a structure in an image | A trained transfer-learning model, accuracy curves with and without augmentation, test-set results, sample predictions |
| Part 2 | EDA + a recommendation engine | Answers to every EDA question, plus a collaborative filtering recommender that returns places similar to a place name |
| Together | One finished project | **One GitHub repo with two notebooks, a README, a short PDF summary deck and a resume line** |

**Rules**
1. Do the steps in order. Each step has **Do / Check / If it breaks**. Don't move on until the Check passes.
2. Do Part 1 fully, then Part 2. They share no data or code, so if one gets stuck, switch.
3. Commit to GitHub at the end of every phase. A small commit is a save point.
4. Keep a **Decisions log** in each notebook: one markdown cell per phase recording what you chose and why.
5. Test every new step on a small slice first (a few images, a few hundred rows), then scale up.

**Debugging:** read the last line of the error → check paths with `!ls <folder>` → print what you have (`df.head()`, `df.shape`, `len(images)`, `model.summary()`) → shrink the problem → *Restart session → Run all* → search the exact error text in quotes with the library name.

**Time plan (4–5 h/day, about 5–6 working days)**

| Stage | Hours | Notes |
|---|---|---|
| Stage 0: repository and folders | 1 | Once |
| Part 1, phases 1–4: setup, data, backbone, model | 5–6 | Unzipping may be slow |
| Part 1, phases 5–7: training and evaluation | 5–8 | Mostly waiting on the GPU |
| Part 2, phases 1–3: frame, inspect, clean | 3 | |
| Part 2, phases 4–6: explore and rank | 5 | |
| Part 2, phases 7–8: recommender and report | 4 | |
| Finish: README, deck, GitHub | 3 | |

---

## 5. Project structure (Stage 0)

Use one repository with a folder per part. Large data and model weights stay out of Git.

```
preserving-heritage-capstone/
├── README.md                         # the page employers read first
├── requirements.txt
├── .gitignore
├── part1_structure_classification/
│   ├── notebook.ipynb                # all of Part 1
│   ├── data/                         # train and test images     (NOT committed)
│   ├── models/                       # saved models              (NOT committed)
│   └── outputs/                      # sample plots, accuracy curves, predictions (committed)
├── part2_tourism_recommender/
│   ├── notebook.ipynb                # all of Part 2
│   ├── data/raw/                     # the three source files, untouched (NOT committed)
│   ├── data/clean/                   # cleaned and merged files
│   └── outputs/                      # charts (committed)
└── report/
    └── capstone2_summary.pdf
```

> 📁 **Local note:** this folder (`Capstone/Capstone2_Heritage_Tourism/`) currently uses the layout from my earlier plan (`data/`, `notebooks/`, `src/`, …). Switch to the tree above when you create the GitHub repo. The original datasets stay in `Capstone/Datasets/Capstone 2/`.

| Step | Do | Check / If it breaks |
|---|---|---|
| **S0.1** | GitHub → New repository `preserving-heritage-capstone`, Public, *Add a README*, Python `.gitignore` | repo shows README.md; name taken → add initials |
| **S0.2** | `git clone https://github.com/YOUR-USERNAME/preserving-heritage-capstone.git`, then `cd` into it | `git status` → *On branch main, nothing to commit*. Login fails → Personal Access Token |
| **S0.3** | folder script below | the tree exists. A folder in the wrong place means you ran it outside the repo |
| **S0.4** | `.gitignore` lines below | a zip copied into the project isn't listed in `git status`. Already added → `git rm --cached <file>` (GitHub rejects > 100 MB) |
| **S0.5** | `requirements.txt`: `tensorflow numpy pandas matplotlib seaborn opencv-python scikit-learn jupyter` (+ `openpyxl` for our xlsx) | sits beside README.md |
| **S0.6** | `git add .` → `git commit -m "Create project folder structure"` → `git push` | rejected → `git pull --rebase`; `src refspec main` → `git branch -M main` |

```python
from pathlib import Path
folders = [
    'part1_structure_classification/data',
    'part1_structure_classification/models',
    'part1_structure_classification/outputs',
    'part2_tourism_recommender/data/raw',
    'part2_tourism_recommender/data/clean',
    'part2_tourism_recommender/outputs',
    'report',
]
for f in folders:
    Path(f).mkdir(parents=True, exist_ok=True)
# Git ignores empty folders, so add a placeholder to the ones we commit
for f in ['part1_structure_classification/outputs', 'part2_tourism_recommender/outputs', 'report']:
    Path(f, '.gitkeep').touch()
```
```gitignore
part1_structure_classification/data/
part1_structure_classification/models/
part2_tourism_recommender/data/raw/
*.zip
*.h5
*.keras
*.weights.h5
.ipynb_checkpoints/
```

---

## 6. Part 1: Structure image classification

All work goes in `part1_structure_classification/notebook.ipynb` (Colab, T4 GPU).

### Phase 1: Project setup
**P1.1 Parent and child folders**
```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/YOUR-USERNAME/preserving-heritage-capstone.git
%cd preserving-heritage-capstone

import os
BASE = 'part1_structure_classification'
for sub in ['data', 'models', 'outputs']:
    os.makedirs(f'{BASE}/{sub}', exist_ok=True)
print(os.listdir(BASE))
```
*already exists* → skip the clone and just `%cd`. If the Drive prompt hangs, a pop-up is waiting.

**P1.2 Runtime:** *Runtime → Change runtime type → T4 GPU* → `!nvidia-smi` prints a GPU table. If you're stuck on CPU (usage limits), training still works but slowly, so use a smaller image size and fewer epochs.

**P1.3 TensorFlow + libraries**
```python
!pip install -q opencv-python scikit-learn seaborn
import tensorflow as tf, cv2, sklearn, seaborn
print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))   # must not be empty
```

**P1.4 Seed**
```python
import random, numpy as np
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
```
💾 Decisions log (runtime) → *File → Save a copy in GitHub* → `P1-1: project setup`

### Phase 2: Load and explore the image data
**P2.1 Unzip**
```python
!cp "/content/drive/MyDrive/dataset_hist_structures 2.zip" /content/data.zip     # our zip holds train + test
!unzip -q /content/data.zip -d part1_structure_classification/data/
!ls part1_structure_classification/data
!df -h /content | tail -1
```
*No such file* → `!ls /content/drive/MyDrive`. If an extra folder level appears, note the real path.

**P2.2 Set folders and count per class**
```python
TRAIN_DIR = 'part1_structure_classification/data/dataset_hist_structures/Stuctures_Dataset'
TEST_DIR  = 'part1_structure_classification/data/dataset_hist_structures/Dataset_test/Dataset_test_original_1478'
for name, d in [('train', TRAIN_DIR), ('test', TEST_DIR)]:
    print(name)
    for cls in sorted(os.listdir(d)):
        p = os.path.join(d, cls)
        if os.path.isdir(p):
            print('  ', cls, len(os.listdir(p)))
```

| Question | Our answer |
|---|---|
| How many classes? | 10 |
| Images per class, train | see section 2 (407–1,919) |
| Images per class, test | see section 2 (57–240) |
| Does test have one subfolder per class? | **Yes** |

**P2.3 Plot 8–10 samples per class (OpenCV)**
```python
import cv2, matplotlib.pyplot as plt, random
def show_samples(cls, n=8):
    folder = os.path.join(TRAIN_DIR, cls)
    files = random.sample(os.listdir(folder), min(n, len(os.listdir(folder))))
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    for ax, f in zip(axes.ravel(), files):
        img = cv2.imread(os.path.join(folder, f))
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))   # OpenCV loads BGR, matplotlib needs RGB
        ax.set_title(f[:12], fontsize=8); ax.axis('off')
    fig.suptitle(cls)
    plt.savefig(f'part1_structure_classification/outputs/samples_{cls}.png', dpi=120, bbox_inches='tight')
    plt.show()
for cls in sorted(os.listdir(TRAIN_DIR)):
    show_samples(cls)
```
**Check:** one grid per class. Write two lines per class: what the images look like, and what could confuse a model (e.g. dome(inner) vs vault).
`cv2.cvtColor … !_src.empty()` means `imread` returned nothing (corrupt file or wrong path). Blue-tinted images mean you forgot BGR→RGB.

**P2.4 Sizes, corrupt files, balance**
```python
from PIL import Image
from collections import Counter
sizes, bad = Counter(), []
for cls in os.listdir(TRAIN_DIR):
    for f in os.listdir(os.path.join(TRAIN_DIR, cls)):
        p = os.path.join(TRAIN_DIR, cls, f)
        try:
            with Image.open(p) as im:
                im.verify(); sizes[im.size] += 1
        except Exception:
            bad.append(p)
print(len(bad), 'corrupt files'); print(sizes.most_common(5))
```
Delete or move corrupt files, and draw a bar chart of images per class. With strong imbalance, plan for per-class results and `class_weight`.
💾 `P1-2: data loaded, counted and explored`

### Phase 3: Choose the backbone
**P3.1 Shortlist**

| Backbone | Size | Strength | Note for a beginner |
|---|---|---|---|
| MobileNetV2 | Small | Fast to train, light | Good first choice on a free GPU |
| ResNet50 | Medium | Strong, widely used | Slower, needs more memory |
| VGG16 | Large | Simple design | Very heavy for its accuracy |

**P3.2 Data pipelines + compare on a small subset** (20% of train becomes validation; **test stays untouched until Phase 7**)
```python
IMG_SIZE = (224, 224); BATCH = 32
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset='training', seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode='categorical')
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset='validation', seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode='categorical')
class_names = train_ds.class_names
n_classes = len(class_names)
print(class_names)
```
Run a **3-epoch trial per backbone** with `build_model` (Phase 4) on `train_ds.take(20)` (about 640 images). Record **backbone | params (M) | sec/epoch | val accuracy**.
`No images found` → `TRAIN_DIR` is wrong. OOM → `BATCH = 16` or `IMG_SIZE = (160, 160)`.

**P3.3 Pretrained weights without the top**
```python
from tensorflow.keras import applications as apps
candidates = {
    'MobileNetV2': (apps.MobileNetV2, apps.mobilenet_v2.preprocess_input),
    'ResNet50':    (apps.ResNet50,    apps.resnet50.preprocess_input),
    'VGG16':       (apps.VGG16,       apps.vgg16.preprocess_input),
}
Backbone, preprocess = candidates['MobileNetV2']      # your choice from P3.2
base = Backbone(include_top=False, weights='imagenet', input_shape=IMG_SIZE + (3,))
print(len(base.layers), 'layers,', base.count_params(), 'parameters')
```
⚠️ **Each backbone expects its own input scaling** (`preprocess_input`), and the wrong scaling is a common cause of poor accuracy. Phase 4 applies it inside the model.

**P3.4 Freeze all conv layers**
```python
base.trainable = False
print('trainable weights in base:', len(base.trainable_weights))   # → 0
```
Write in the Decisions log: the backbone, the comparison table, and one sentence on why (e.g. *the smallest model that scored close to the larger ones*).
💾 `P1-3: backbone chosen with comparison table`

### Phase 4: Build and compile the model
**P4.1 Dense + activation** (wrap it in a function so the Phase 7 loop can rebuild it)
```python
from tensorflow.keras import layers, models
def build_model(base, preprocess, n_classes, dense_units=128, dropout=0.3, lr=1e-3):
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = layers.Lambda(preprocess)(inputs)              # the backbone's own scaling (P3.3)
    x = base(x, training=False)                        # keeps frozen layers in inference mode
    x = layers.GlobalAveragePooling2D()(x)             # turns the feature maps into one vector
    x = layers.Dense(dense_units, activation='relu')(x)   # your first trainable layer
    x = layers.Dropout(dropout)(x)                     # P4.2
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),   # P4.3
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_model(base, preprocess, n_classes)
model.summary()
```
**Check:** the trainable parameter count is far smaller than the non-trainable count, and the last layer has `n_classes` outputs. If you see a `Lambda` serialization warning, save the weights too (P7.5).

**P4.2 Dropout:** `dropout=0.3` randomly switches off 30% of units in each step, so the model is less likely to memorize the training images.

**P4.3 Compile:** Adam, `categorical_crossentropy`, accuracy. This matches `label_mode='categorical'`. If you switch to `label_mode='int'`, use `sparse_categorical_crossentropy`.

**P4.4 Custom callback (required by the brief)**
```python
class StopAtAccuracy(tf.keras.callbacks.Callback):
    def __init__(self, target=0.90):
        super().__init__(); self.target = target
    def on_epoch_end(self, epoch, logs=None):
        if logs.get('val_accuracy', 0) >= self.target:
            print(f'\nReached {self.target:.0%} validation accuracy at epoch {epoch+1}, stopping.')
            self.model.stop_training = True

stop_cb = StopAtAccuracy(target=0.90)
```
If it never fires, print `logs.keys()` inside `on_epoch_end` and use the exact key. Start the target at 0.90 and adjust it after the first run.
💾 `P1-4: model built, compiled, callback written`

### Phase 5: Train WITHOUT augmentation (baseline)
```python
# P5.1 pipelines (rescaling already happens inside the model)
AUTOTUNE = tf.data.AUTOTUNE
train_plain = train_ds.cache().shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_plain   = val_ds.cache().prefetch(AUTOTUNE)

# P5.2 epochs and steps (Keras works the steps out from tf.data; note them anyway)
EPOCHS = 20
steps_per_epoch  = tf.data.experimental.cardinality(train_ds).numpy()
validation_steps = tf.data.experimental.cardinality(val_ds).numpy()
print(steps_per_epoch, validation_steps)

# P5.3 train from fresh weights
model = build_model(base, preprocess, n_classes)
history_plain = model.fit(train_plain, validation_data=val_plain,
                          epochs=EPOCHS, callbacks=[stop_cb])

# P5.4 save history
import json
with open('part1_structure_classification/outputs/history_plain.json', 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history_plain.history.items()}, f)
```
- `ResourceExhausted` / crash → remove `.cache()`.
- Val accuracy near `1/n_classes` (0.10) and not moving → check preprocessing (P3.3), loss (P4.3), frozen base. `nan` loss → `lr=1e-4`. Very slow → not on GPU.
- Write one line: best val accuracy and the epoch it came at.

💾 `P1-5: baseline trained without augmentation`

### Phase 6: Train WITH augmentation and read the curves
```python
# P6.1 augmentation: training data only, never val/test
augment = tf.keras.Sequential([
    layers.RandomFlip('horizontal'),
    layers.RandomRotation(0.1),          # up to about 36 degrees
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.1, 0.1),  # shift
])
train_aug = train_ds.map(lambda x, y: (augment(x, training=True), y),
                         num_parallel_calls=AUTOTUNE).shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
```
**Check:** plot 9 augmented versions of one image (3×3) → `outputs/augmentation_examples.png`. They should look like the same structure from slightly different views. If left/right matters for some structures, consider dropping the flip and log it.

```python
# P6.2 same settings and callback
model_aug = build_model(base, preprocess, n_classes)
history_aug = model_aug.fit(train_aug, validation_data=val_plain,
                            epochs=EPOCHS, callbacks=[StopAtAccuracy(target=0.90)])
with open('part1_structure_classification/outputs/history_aug.json', 'w') as f:
    json.dump({k: [float(v) for v in vals] for k, vals in history_aug.history.items()}, f)

# P6.3 accuracy per epoch
def plot_hist(h, title, fname):
    plt.figure(figsize=(7, 4))
    plt.plot(h.history['accuracy'], label='train')
    plt.plot(h.history['val_accuracy'], label='validation')
    plt.xlabel('epoch'); plt.ylabel('accuracy'); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.savefig(f'part1_structure_classification/outputs/{fname}', dpi=120, bbox_inches='tight')
    plt.show()
plot_hist(history_plain, 'Without augmentation', 'curve_plain.png')
plot_hist(history_aug, 'With augmentation', 'curve_aug.png')
```
Training is slower with augmentation, which is normal (`cache()` no longer applies to the augmented images).
**P6.4 Where overfitting starts:** find the first epoch where the train–val gap grows while val stops improving, and write one line per run. Val above train isn't an error (dropout and augmentation make training harder). If both curves are low and flat, that's **underfitting**.
💾 `P1-6: augmentation run and accuracy curves`

### Phase 7: Overfitting decision, evaluate, predict, save
**P7.1 Decision rule**

| What you see | Decision | What to change in Phase 4 |
|---|---|---|
| Val accuracy close to train, and good enough | **No** → go to P7.2 | nothing |
| Train far above val (gap > ~10 points) | **Yes**: tune and retrain | dropout 0.5, fewer dense units (64), more augmentation |
| Both accuracies low and flat | **Yes**: tune and retrain | underfitting: more dense units (256), lower LR, more epochs, or another backbone |

Loop: change **one thing** in `build_model`, rerun P6.2 and P6.3, and **cap it at 3 retrains**. Keep a table: *attempt | change | best val acc | train–val gap*.

**P7.2 Test set (use it once, at the end)**
```python
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH,
    label_mode='categorical', shuffle=False, class_names=class_names)
loss, acc = model_aug.evaluate(test_ds)
print(f'Test accuracy: {acc:.3f}')

from sklearn.metrics import classification_report, confusion_matrix
y_true = np.concatenate([y.numpy().argmax(1) for _, y in test_ds])
y_pred = model_aug.predict(test_ds).argmax(1)
print(classification_report(y_true, y_pred, target_names=class_names))
```
Pass `class_names` so the label order matches training.

**P7.3 With vs without augmentation**

| Run | Best val accuracy | Test accuracy | Train-to-val gap |
|---|---|---|---|
| Without augmentation | | | |
| With augmentation | | | |

```python
import seaborn as sns
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
plt.xlabel('predicted'); plt.ylabel('true')
plt.savefig('part1_structure_classification/outputs/confusion_matrix.png', dpi=120, bbox_inches='tight')
```
Write two sentences: which run is better, and which two classes get mixed up most. That's your Part 1 result.

**P7.4 Predict on new samples**
```python
import glob
files = random.sample(glob.glob(TEST_DIR + '/*/*') or glob.glob(TEST_DIR + '/*'), 8)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, f in zip(axes.ravel(), files):
    img = tf.keras.utils.load_img(f, target_size=IMG_SIZE)
    p = model_aug.predict(np.expand_dims(tf.keras.utils.img_to_array(img), 0), verbose=0)[0]
    ax.imshow(img); ax.axis('off')
    ax.set_title(f'{class_names[p.argmax()]} ({p.max():.0%})', fontsize=9)
plt.savefig('part1_structure_classification/outputs/predictions.png', dpi=120, bbox_inches='tight')
```
Include at least one **wrong** prediction in your write-up and say why you think it happened.

**P7.5 Save and summarize**
```python
model_aug.save('part1_structure_classification/models/structure_classifier.keras')
model_aug.save_weights('part1_structure_classification/models/structure_classifier.weights.h5')
```
Final markdown cell: goal, backbone and why, the P7.3 table, test accuracy, one limitation, one next step. `models/` isn't committed, so keep a copy in Drive. If the `.keras` file won't load (because of the `Lambda` layer), rebuild with `build_model` and call `load_weights`.
💾 `P1-7: evaluation, predictions and summary`. **Part 1 is done.**

---

## 7. Part 2: Tourism EDA and recommender

All work goes in `part2_tourism_recommender/notebook.ipynb`. It doesn't depend on Part 1.

### Phase 1: Frame the problem
- **P2-1.1 Business question:** *a tourism company wants to understand tourists and places across **Indonesia** (the guide says India, but the data is Indonesian), and to recommend places a tourist is likely to enjoy.*
- **P2-1.2 Question → output plan**

| Question from the problem statement | Output | Phase |
|---|---|---|
| Who are the tourists (age, where from)? | Charts and counts | 4 |
| Which places and categories exist, and what suits each city? | Counts and charts | 5 |
| Which are the most loved places, the best city, the best category? | Ranked tables | 6 |
| What should we recommend to a tourist? | Recommender function | 7 |

- **P2-1.3** New Colab notebook, clone the repo as in P1.1, and confirm that `data/raw`, `data/clean` and `outputs` exist.

### Phase 2: Inspect the data
```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
RAW = 'part2_tourism_recommender/data/raw/'
places  = pd.read_excel(RAW + 'tourism_with_id.xlsx')      # ours is .xlsx (guide: read_csv('tourisim_with_id.csv'))
users   = pd.read_csv(RAW + 'user.csv')
ratings = pd.read_csv(RAW + 'tourism_rating.csv')
places = places.loc[:, ~places.columns.astype(str).str.startswith('Unnamed')]   # drop the 2 empty columns
for name, df in [('places', places), ('users', users), ('ratings', ratings)]:
    print(name, df.shape); display(df.head(3))
```
- *FileNotFoundError* → `!ls part2_tourism_recommender/data/raw`. *UnicodeDecodeError* → `encoding='latin-1'`. Everything in one column → try `sep=';'`.
- **P2-2.2:** `df.info()`, `df.describe(include='all')`, `df.isna().sum()`, `df.duplicated().sum()` for each table. Write a note per table: rows, columns, what one row means, which column is the id.
- **P2-2.3 Do the ids match?**
```python
print('users in ratings but not in users :', len(set(ratings.User_Id) - set(users.User_Id)))
print('places in ratings but not in places:', len(set(ratings.Place_Id) - set(places.Place_Id)))
```
Both should be 0. If not, note how many rows are affected; Phase 3 decides what to do.

### Phase 3: Clean the data
- **P2-3.1 Missing values and duplicates:** decide per column (drop the row / fill with the median or mode / leave it if unused), then `df.drop_duplicates()`. Print the shape before and after.
- **P2-3.2 Types and text:** ids as ints, ratings as numbers, and tidy text, e.g. `df['City'] = df['City'].str.strip().str.title()`. Split Location into city and province.
- **P2-3.3 Anomalies:** ages outside ~5–90, ratings outside the scale, prices below 0. Use `df.describe()` and a box plot, decide fix / remove / keep, and note how many rows each decision changed.
- **P2-3.4 Save**
```python
CLEAN = 'part2_tourism_recommender/data/clean/'
places.to_csv(CLEAN + 'places_clean.csv', index=False)
users.to_csv(CLEAN + 'users_clean.csv', index=False)
ratings.to_csv(CLEAN + 'ratings_clean.csv', index=False)
```
Keep a cleaning-log table (*rows before | rows after | reason*). If you remove more than ~10% of rows, stop and recheck the rule.
💾 `P2-1 to 3: data framed, inspected and cleaned`

### Phases 4 and 5: Explore the tourists and the places
For every chart: a title, axis labels, save it to `part2_tourism_recommender/outputs/`, and **one line starting "Observation:"** underneath.

**Phase 4: tourists**
```python
# P2-4.1 age distribution
sns.histplot(users['Age'], bins=15, kde=True)
plt.title('Age distribution of tourists'); plt.xlabel('Age')
plt.savefig('part2_tourism_recommender/outputs/age_distribution.png', dpi=120, bbox_inches='tight')

# P2-4.2 where tourists come from (our Location is "City, Province")
users[['City', 'Region']] = users['Location'].str.split(',', n=1, expand=True)
users['City'].value_counts().head(10).plot(kind='barh')
plt.gca().invert_yaxis(); plt.title('Top 10 tourist origins'); plt.xlabel('Tourists')

# P2-4.3 ratings per user
per_user = ratings.groupby('User_Id')['Place_Ratings'].agg(['count', 'mean'])
print(per_user.describe())
per_user['count'].plot(kind='hist', bins=20, title='Ratings given per tourist')
```
**P2-4.4** Merge users with ratings on `User_Id`, then compare the average rating across age groups (`pd.cut(users.Age, [0, 20, 30, 40, 50, 100])`) and across the top origins. Make one table and one chart, and say whether any group rates noticeably higher.

**Phase 5: places**
```python
places['Category'].value_counts().plot(kind='bar', title='Places per category')        # P2-5.1
ct = pd.crosstab(places['City'], places['Category'])                                   # P2-5.2
sns.heatmap(ct, annot=True, fmt='d', cmap='Blues')
```
- **P2-5.2 Check:** for each city, write which category dominates. That answers *what each city is best suited for*.
- **P2-5.3 Best city for nature:** filter the nature-type categories (print `places['Category'].unique()` first and list your choice so a reader can disagree), group by city, and rank by number of places **and** average rating.
- **P2-5.4 Spread of price, time and rating**
```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['Price', 'Time_Minutes', 'Rating']):
    sns.histplot(places[col], bins=20, ax=ax); ax.set_title(col)
```
Note the typical values and outliers, and show a table of 5 cheap, highly rated places. If a column holds text like `Rp 20.000` or `2 hours`, convert it into a **new** numeric column.
💾 `P2-4 and 5: tourists and places explored`

### Phase 6: Combine and rank
```python
# P2-6.1 merge step by step
m1 = ratings.merge(places, on='Place_Id', how='left')
master = m1.merge(users, on='User_Id', how='left')
print(ratings.shape, m1.shape, master.shape)        # all three row counts must be equal
master.isna().sum()
```
If the row count grows, one table has duplicate ids (`places.Place_Id.duplicated().sum()`). `Location_x` / `Location_y` means you should rename a column before merging.
**P2-6.2:** save `master` to `data/clean/master.csv`, and write the three row counts in the notebook. That's your proof the merge didn't lose or invent data.

```python
# P2-6.3 most loved spots, with a minimum number of ratings so one 5-star review doesn't win
stats = master.groupby(['Place_Id', 'Place_Name']).agg(
    avg_rating=('Place_Ratings', 'mean'), n=('Place_Ratings', 'count')).reset_index()
MIN_N = 10                     # choose from the spread of n
top_places = stats[stats.n >= MIN_N].sort_values('avg_rating', ascending=False).head(10)
top_places

# P2-6.4 best city and best category
by_city = master.groupby('City').agg(avg_rating=('Place_Ratings', 'mean'),
                                     n=('Place_Ratings', 'count')).sort_values('avg_rating', ascending=False)
by_cat  = master.groupby('Category').agg(avg_rating=('Place_Ratings', 'mean'),
                                         n=('Place_Ratings', 'count')).sort_values('avg_rating', ascending=False)
```
Show a top-10 table and bar chart, and also the top 10 **by number of ratings** (most visited). Say whether the two lists agree. Name the best city and category with their counts; a very high average on a very small count is weak evidence.
💾 `P2-6: merged master table and rankings`

### Phase 7: Build the recommender (collaborative filtering)
*Collaborative filtering means places that the same people rated alike are similar, so if you liked one, you'll probably like its neighbours.*

```python
# P2-7.1 user × place matrix
matrix = master.pivot_table(index='User_Id', columns='Place_Name', values='Place_Ratings')
print(matrix.shape)
sparsity = matrix.isna().sum().sum() / matrix.size
print(f'{sparsity:.1%} of cells are empty')       # mostly empty is normal (~92% for us)

# P2-7.2 item–item cosine similarity (centre each tourist's ratings first, then fill with 0)
from sklearn.metrics.pairwise import cosine_similarity
centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0)
sim = pd.DataFrame(cosine_similarity(centered.T), index=matrix.columns, columns=matrix.columns)
sim.iloc[:5, :5]

# P2-7.3 recommend function
def recommend(place_name, n=5):
    if place_name not in sim.index:
        close = [p for p in sim.index if place_name.lower() in p.lower()]
        return f'Not found. Did you mean: {close[:5]}' if close else 'Place not found.'
    scores = sim[place_name].drop(place_name).sort_values(ascending=False).head(n)
    out = scores.rename('similarity').to_frame()
    return out.join(places.drop_duplicates('Place_Name').set_index('Place_Name')[['City', 'Category']])

recommend('Monumen Nasional')
```
- **Check:** `sim` is square, with 1.0 on the diagonal and values between −1 and 1. `recommend(...)` returns 5 rows with similarity, city and category.
- **Optional (SVD):** use `sklearn.decomposition.TruncatedSVD(n_components=20)` on `centered` and compare its neighbours with the cosine ones. Do this only after the cosine version works.
- `KeyError` on the join → place names differ in spacing, so apply `.str.strip()` to both. An all-zero similarity column means the place has too few ratings; mention this in the limits. If memory is an issue, keep only places with ≥5 ratings.

**P2-7.4 Test on three known places** from different categories (e.g. one nature, one cultural, one amusement park). Write one sentence each on whether the recommendations make sense (same category or city?) and put them in a small table. If they look random, check the sparsity and raise the minimum-ratings filter.
**Honest limit:** it can't recommend for a place with almost no ratings (**cold start**), and it doesn't use price or time yet.
💾 `P2-7: collaborative filtering recommender`

### Phase 8: Insights and report
- **P2-8.1 Key findings:** 5 short bullets, **each with a number** and the chart it comes from: who the tourists are, where they come from, which city suits which activity, the most loved places, the best city and category. A finding without a number is an opinion.
- **P2-8.2 Limits:** sparse ratings (weak for little-rated places); a limited set of places and tourists; ratings may be biased towards people who liked the trip; price and time aren't used in the recommendations.
- **P2-8.3 Marketing actions:** 3 actions, each tied to a finding. Shape: *"Young adults from city X are the largest group, so target X with the nature packages of city Y."*
- **P2-8.4 Final summary cell:** goal, data, method, top result, a recommender demo (one example output), next steps (add price and time to the recommender; try a hybrid with content-based filtering).

💾 `P2-8: insights, limits and marketing actions`. **Part 2 is done.**

---

## 8. Finish

**F.1 README sections, in this order:** title and one-line goal → the problem in two sentences → **results at the top** (Part 1 test accuracy + the accuracy-curve image; Part 2 top finding + a recommender example) → how it works (5-line summary per part) → folder structure → how to run (Colab link per notebook, dataset sources, `pip install -r requirements.txt`) → limits and next steps. *A stranger should understand the project in 60 seconds from the first screen.*

**F.2 8-slide deck → `report/capstone2_summary.pdf`**

| Slide | Content |
|---|---|
| 1 | Title and the one-line goal |
| 2 | The two problems (heritage structure classification; tourism insights and recommender) |
| 3 | Part 1 method: backbone, frozen layers, dense head, callback |
| 4 | Part 1 result: accuracy curves with and without augmentation, test accuracy |
| 5 | Part 1 predictions, including one honest mistake |
| 6 | Part 2 key findings (3 charts at most) |
| 7 | Part 2 recommender demo and marketing actions |
| 8 | Limits, next steps, GitHub link |

*Each slide has one message in its title and at most one chart.*

**F.3 Push**
```bash
git status
git add .
git commit -m "Final: README, report and outputs"
git push origin main
```
Open the repo in a private browser window. Check that the README renders, the images show, no dataset or model file was uploaded, and the notebooks open with their outputs. `file too large` → `git rm --cached <file>`. A notebook with no outputs on GitHub was saved with outputs cleared, so rerun it and save again.

**F.4** Add a description and topics `transfer-learning`, `tensorflow`, `image-classification`, `recommender-system`, `eda`, then pin the repo.

**F.5 Resume lines**
- *Built a transfer-learning image classifier (TensorFlow, [backbone]) for heritage structures with a custom early-stopping callback and augmentation, reaching [X]% test accuracy.*
- *Analysed [N] tourist ratings across [M] places with pandas and built an item-based collaborative-filtering recommender returning the top-5 similar places.*
- *Delivered notebooks, README and a summary deck on GitHub: [link].*

---

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `No images found` | wrong folder, or an extra folder level after unzip | `!ls` the data folder; point `TRAIN_DIR` at the folder holding the class subfolders (note: `Stuctures_Dataset`) |
| Colours look blue-tinted | OpenCV loads BGR | `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` |
| Very slow training | runtime is CPU | Runtime → T4 GPU, restart |
| `CUDA out of memory` | batch or image size too large | `BATCH = 16` or `IMG_SIZE = (160, 160)` |
| Accuracy stuck near `1/n_classes` | wrong preprocessing, wrong loss, or base not frozen | check P3.3, P4.3, P3.4 |
| Loss becomes `nan` | learning rate too high | `lr=1e-4` |
| Train far above val accuracy | overfitting | Phase 7 loop: more dropout, fewer units, more augmentation |
| Both accuracies low | underfitting | more units, lower LR, more epochs, other backbone |
| Callback never stops training | target too high or log key differs | lower the target; print `logs.keys()` |
| Test evaluation fails on shapes/labels | test folder differs from train | pass `class_names`; match folder names |
| Saved model won't load | `Lambda` layer in the model | rebuild with `build_model` + `load_weights` |
| `FileNotFoundError` on a data file | name or path differs | `!ls` the folder (ours: `tourism_with_id.xlsx`) |
| Merge makes more rows than ratings | duplicate ids in places or users | deduplicate, then merge again |
| `Location_x` and `Location_y` after merge | same column in two tables | rename one before merging |
| Recommender returns all zeros | place has few ratings | filter by minimum ratings; mention cold start |
| `file too large` on push | data or model file not ignored | `git rm --cached <file>`, update `.gitignore`, push again |

---

## 10. Final checklist
- [ ] Repository has the agreed folder structure, README, requirements and `.gitignore`
- [ ] Part 1: data counted and plotted, backbone comparison table, frozen base, dense layers with dropout, custom callback
- [ ] Part 1: runs with and without augmentation, accuracy curves saved, overfitting decision logged (at most 3 retrains)
- [ ] Part 1: test accuracy, per-class report, confusion matrix, sample predictions, saved model, summary cell
- [ ] Part 2: three files inspected, ids checked, cleaning log written, clean files saved
- [ ] Part 2: tourist and place EDA with an observation under each chart
- [ ] Part 2: merged master table with row counts checked, top places, best city and best category
- [ ] Part 2: recommender built, tested on three places, limits written
- [ ] Findings, limits and three marketing actions written
- [ ] Summary PDF in `report/`, pushed to GitHub, private-window check done
- [ ] Resume lines contain real numbers from the notebooks
