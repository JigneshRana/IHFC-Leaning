# Capstone 1: Autonomous Driving

> **One file with everything for Capstone 1:** the problem statement, facts checked against our data, both flowcharts, the project structure and the full step-by-step guide.
> Sources: the course problem statement PDF, plus the 3 linked artifacts from *"START HERE: Capstone Artifact Links"*:
> - Flowchart A: https://claude.ai/artifact/7LGdP7KUJoRJWEvWLJnERn
> - Flowchart B: https://claude.ai/artifact/Xnv4isnHgXuxsfaPGYMdEA
> - Step-by-step guide: https://claude.ai/artifact/X1Q1fUb73HFX1RJBNEtTkR

---

## Contents
1. [Problem statement](#1-problem-statement)
2. [Our data: verified facts and gotchas](#2-our-data-verified-facts-and-gotchas)
3. [Flowcharts](#3-flowcharts)
4. [Rules, debugging habits, time plan](#4-rules-debugging-habits-time-plan)
5. [Project structure (Stage 0)](#5-project-structure-stage-0)
6. [Part A: CNN vehicle detection (phases A1–A6)](#6-part-a-cnn-vehicle-detection)
7. [Part B: Tesla deaths analysis (phases B1–B8)](#7-part-b-tesla-deaths-analysis)
8. [Finish: README, deck, GitHub, resume](#8-finish)
9. [Troubleshooting](#9-troubleshooting)
10. [Final checklist](#10-final-checklist)

---

## 1. Problem statement

| | Part A | Part B |
|---|---|---|
| **Objective** | Build a deep-learning model that **predicts the type of vehicle** in an image and **localizes it with a rectangular bounding box** | **Analyze the usage of autopilot and its effect on road safety** |
| **Dataset** | `Images.zip` (images of vehicles on roads) + labels | `Tesla - Deaths.csv` |
| **Type** | Object detection (computer vision) | EDA / data analysis (pandas) |

**Part A tasks (from the brief):**
1. Create a parent folder for custom model training, with child folders for the data.
2. Prepare the dataset for training. Unzipping is slow, depending on the VM's compute.
3. Create a CNN architecture of your choice for object detection. Architecture choice is important, so pick what works best for this dataset.
4. Evaluate the model and check the test results.
5. Run inference on sample images and check that vehicles are detected accurately.

**Part B tasks (from the brief):**
1. Preliminary inspection (data types, missing values, duplicates) and dropping irrelevant columns.
2. EDA: events by date, per year, per day, for each state and country.
3. Death events: victims per accident, how many times Tesla drivers died, proportion of events with one or more occupant deaths, cyclist/pedestrian hits, occupant or driver deaths together with a cyclist/pedestrian, how often a Tesla collided with other vehicles.
4. Event distribution across models, and the distribution of verified Tesla autopilot deaths.

**Tesla-Deaths.csv columns (as described in the brief):** Case #, Year, Date, Country, State, Description, Deaths, Tesla driver, Tesla occupant, Other vehicle, Cyclists/ Peds, TSLA+cycl / peds, Model, Autopilot claimed, Verified Tesla Autopilot Deaths, Verified Tesla Autopilot Deaths + All Deaths Reported to NHTSA SGO, Source, Note, Deceased 1–4.

---

## 2. Our data: verified facts and gotchas

> I checked these against the files in `Capstone/Datasets/Capstone 1/`. They are **not** in the guide, which was written without seeing the data.

### Part A: `Datasets/Capstone 1/Part 1/`

| Item | Value |
|---|---|
| Images | **5,626 JPGs** in `Images/` (148 MB; `Images.zip` is 135 MB) |
| Labels | `labels.csv`: **no header row**. Each row is `image_id, class, xmin, ymin, xmax, ymax` (absolute pixels) |
| Label rows | 351,549 rows covering **110,000 image ids**. Only **17,967 boxes** belong to the 5,626 images we have |
| Image sizes | **Not all the same** (e.g. 342×228, 720×480), so read each image's own width/height when normalizing |
| Classes (11) | car, pickup_truck, motorized_vehicle, bus, articulated_truck, work_van, pedestrian, single_unit_truck, bicycle, non-motorized_vehicle, motorcycle |

**Boxes per class (only for the 5,626 images we have):**

| class | boxes | | class | boxes |
|---|---|---|---|---|
| car | 12,076 | | articulated_truck | 461 |
| pickup_truck | 2,136 | | pedestrian | 340 |
| motorized_vehicle | 1,295 | | single_unit_truck | 303 |
| bus | 561 | | bicycle | 130 |
| work_van | 462 | | non-motorized_vehicle | 108 |
| | | | motorcycle | 95 |

⚠️ **What this means for the guide:**
- In step A2.3 our case is the last row of the table: *"A `.csv` with xmin, ymin, xmax, ymax → group rows by image name"*. The labels are not VOC XML.
- **Filter `labels.csv` to the image ids that exist** before converting. Otherwise you'll create label files for about 104k missing images.
- Read the CSV with `header=None, names=['id','cls','xmin','ymin','xmax','ymax']`, and keep the id as a zero-padded string (`dtype={'id': str}`) so it matches `00000000.jpg`.
- Classes are very imbalanced (car is about 127× motorcycle). Expect low per-class mAP for the rare classes, and say so in the limits.

### Part B: `Datasets/Capstone 1/Part 2/Tesla - Deaths.csv`
- **307 rows**. The file name has spaces (`Tesla - Deaths.csv`), not `Tesla-Deaths.csv` as in the guide.
- **Encoding is latin-1**, so use `pd.read_csv(path, encoding='latin-1')`.
- Column names have leading and trailing spaces (`' Deaths '`), so run `df.columns = df.columns.str.strip()`. There are also **2 empty, unnamed columns**; drop them.

---

## 3. Flowcharts

### 3.1 Part A: CNN object detection

**Original board** (snapshot of the linked artifact):

![Part A flowchart (original)](images/flowchart_partA_original.png)

**Redrawn (Mermaid; renders in VS Code preview and on GitHub):**

```mermaid
flowchart LR
    classDef phase fill:#4a90e2,color:#fff,stroke:#2d6cb5
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb
    classDef dec fill:#f0a030,color:#fff,stroke:#c07810

    P1[1 Project setup]:::phase --> P2[2 Prepare the dataset]:::phase --> P3[3 Choose the CNN]:::phase --> P4[4 Train the model]:::phase --> P5[5 Evaluate on test data]:::phase --> D{Good enough?}:::dec
    D -- Yes --> P6[6 Run inference]:::phase
    D -- "No: tune and retrain" --> P4

    P1 --- a1[Create parent folder for custom model training]:::task --- a2[Add child folders: data, models, outputs]:::task --- a3[Pick runtime: Colab GPU or local VM]:::task --- a4[Install libraries, fix random seed]:::task
    P2 --- b1[Unzip Images.zip, start with a small subset]:::task --- b2[Inspect images, labels, vehicle classes; drop corrupt files]:::task --- b3[Convert boxes to model label format]:::task --- b4[Split into train / validation / test]:::task
    P3 --- c1[Shortlist detectors: YOLO, SSD, Faster R-CNN]:::task --- c2[Compare speed, accuracy, model size]:::task --- c3[Pick a pretrained CNN backbone: transfer learning]:::task --- c4[Write down why it fits this dataset]:::task
    P4 --- d1[Set image size, batch size, epochs]:::task --- d2[Add augmentation: flip, scale, brightness]:::task --- d3[Loss covers vehicle class and box position]:::task --- d4[Train with checkpoints + early stopping; watch curves]:::task
    P5 --- e1[Run model on test set]:::task --- e2[Compute IoU, precision, recall, mAP@0.5]:::task --- e3[Confusion matrix across vehicle types]:::task --- e4[Review missed and false detections]:::task
    P6 --- f1[Choose sample images incl. hard cases]:::task --- f2[Run inference: boxes, labels, scores]:::task --- f3[Check vehicles found & named correctly]:::task --- f4[Save model, summarize findings]:::task
```

> Decision rule: *agree the target mAP before training*, so "good enough" is a measured check rather than a guess.

### 3.2 Part B: Tesla deaths analysis

![Part B flowchart (original)](images/flowchart_partB_original.png)

```mermaid
flowchart LR
    classDef prep fill:#4a90e2,color:#fff
    classDef ana fill:#5cb85c,color:#fff
    classDef rep fill:#9b7fe6,color:#fff
    classDef task fill:#e8e8e8,color:#222,stroke:#bbb

    B1[1 Frame the problem]:::prep --> B2[2 Inspect the data]:::prep --> B3[3 Clean and prepare]:::prep --> B4[4 Events over time and place]:::ana --> B5[5 Death patterns]:::ana --> B6[6 Collision patterns]:::ana --> B7[7 Models and autopilot]:::ana --> B8[8 Insights and report]:::rep

    B1 --- t11[Restate goal: autopilot use & road safety]:::task --- t12[List every question the slides ask]:::task --- t13[Pick a table or chart per answer]:::task --- t14[Open notebook, import pandas & plotting libs]:::task
    B2 --- t21[Load Tesla-Deaths.csv]:::task --- t22[Check shape, column names, dtypes]:::task --- t23[Count missing values per column]:::task --- t24[Count duplicate rows & repeated case numbers]:::task
    B3 --- t31[Drop unused columns: source, deceased names]:::task --- t32[Convert Date to datetime; fix numeric types]:::task --- t33[Handle missing values; remove duplicates]:::task --- t34[Add helper columns: year, month, weekday]:::task
    B4 --- t41[Count events by date]:::task --- t42[Count events per year]:::task --- t43[Count events per day of week]:::task --- t44[Break each count down by state and country]:::task
    B5 --- t51[Deaths per accident: counts & histogram]:::task --- t52[How many times did the Tesla driver die?]:::task --- t53[Share of events with >=1 occupant death]:::task --- t54[Deaths by year, to spot a trend]:::task
    B6 --- t61[Cyclist / pedestrian hits: distribution]:::task --- t62[Driver/occupant death + cyclist/pedestrian]:::task --- t63[How often a Tesla hit other vehicles]:::task --- t64[Chart each result with labelled bars]:::task
    B7 --- t71[Events by Tesla model: counts & chart]:::task --- t72[Distribution of verified autopilot deaths]:::task --- t73[Compare autopilot-claimed events vs rest]:::task --- t74[Flag rows with missing model / autopilot]:::task
    B8 --- t81[Write one finding per question]:::task --- t82[State limits: reported cases, no miles driven]:::task --- t83[Say what it suggests about autopilot & safety]:::task --- t84[Save the notebook and the clean CSV]:::task
```

> Part B is a pandas table analysis. It needs no code or output from Part A; the two parts share only the theme.

---

## 4. Rules, debugging habits, time plan

**Rules**
1. Do the steps in order. Every step has **Do**, **Check** (how you know it worked) and **If it breaks** (most likely fixes). Don't move on until the Check passes.
2. Keep the objectives exactly as given. Part A: predict the vehicle type and draw a box around it. Part B: analyze autopilot use and its effect on road safety.
3. Commit to GitHub at the end of every phase. A small commit is a save point you can return to.
4. Keep a **Decisions log** in each notebook: one markdown cell per phase recording what you chose and why. It becomes your report later.
5. Do Part A first, then Part B. They share no data or code, so if one gets stuck you can switch to the other.

**Debugging any problem**
1. Read the **last line** of the error message. It names the real problem.
2. Check paths first: `!ls <folder>`. Most beginner errors are wrong paths or names.
3. Print what you have: `df.head()`, `df.shape`, `len(images)`, `type(x)`.
4. Shrink the problem (5 images, 20 rows) until it works, then scale up.
5. If behaviour is strange, use Colab *Runtime → Restart session → Run all*. Old hidden state causes many odd errors.
6. Search the exact error text, in quotes, together with the library name.

**What you need:** a Google account (free-tier Colab + Drive), GitHub + Git, the libraries (pandas, numpy, matplotlib, seaborn, ultralytics, opencv-python), and the two datasets.

**Time plan (4–5 h/day, about 5–6 working days)**

| Stage | Hours | Notes |
|---|---|---|
| Stage 0: repo and folders | 1 | Once |
| A1–A3: setup, data, model choice | 5–7 | Unzipping can be slow |
| A4: training | 3–6 | Mostly waiting on the GPU |
| A5–A6: evaluate, inference | 3 | Includes one retrain loop |
| B1–B3: frame, inspect, clean | 3 | |
| B4–B7: analysis | 8 | |
| B8 + Finish: report, README, deck | 5 | |

```mermaid
gantt
    title Capstone 1 time plan (hours)
    dateFormat X
    axisFormat %s
    section Setup
    Stage 0           :0, 1
    section Part A
    A1-A3 setup/data/model :1, 7
    A4 training            :7, 13
    A5-A6 eval/inference   :13, 16
    section Part B
    B1-B3 frame/clean      :16, 19
    B4-B7 analysis         :19, 27
    section Finish
    B8 + README/deck       :27, 32
```

---

## 5. Project structure (Stage 0)

```
autonomous-driving-capstone/
├── README.md
├── requirements.txt
├── .gitignore
├── part_a_vehicle_detection/
│   ├── notebook.ipynb          # all of Part A
│   ├── data/                   # images, labels, data.yaml   (NOT committed)
│   ├── models/                 # best.pt                     (NOT committed)
│   └── outputs/                # runs, curves, confusion matrix, inference images
├── part_b_tesla_analysis/
│   ├── notebook.ipynb          # all of Part B
│   ├── data/raw/               # Tesla-Deaths.csv, never edited (NOT committed)
│   ├── data/clean/             # tesla_deaths_clean.csv
│   └── outputs/                # charts (PNG)
└── report/
    └── capstone_summary.pdf    # 7-slide deck
```

| Step | Do | Check / If it breaks |
|---|---|---|
| **S0.1** Create repo | GitHub → New repository `autonomous-driving-capstone`, Public, tick *Add a README*, Python `.gitignore` | Repo shows README.md. If the name is taken, add your initials |
| **S0.2** Clone | `git clone https://github.com/YOUR-USERNAME/autonomous-driving-capstone.git` then `cd` into it (for Colab, see A1.1) | `git status` shows *On branch main / nothing to commit*. If login fails, use a Personal Access Token or GitHub Desktop |
| **S0.3** Folder tree | run the script below inside the repo | tree matches the one above |
| **S0.4** `.gitignore` | append the lines below (GitHub rejects files > 100 MB) | after copying `Images.zip` in, `git status` doesn't list it. Already added? `git rm --cached <file>` |
| **S0.5** `requirements.txt` | `pandas numpy matplotlib seaborn jupyter ultralytics opencv-python pyyaml scikit-learn` (one per line) | sits beside README.md |
| **S0.6** First commit | `git add .` → `git commit -m "Create project folder structure"` → `git push` | rejected (non-fast-forward)? `git pull --rebase` then push. `src refspec main`? `git branch -M main` |

```python
# S0.3: create the exact folder tree
from pathlib import Path
folders = [
    'part_a_vehicle_detection/data',
    'part_a_vehicle_detection/models',
    'part_a_vehicle_detection/outputs',
    'part_b_tesla_analysis/data/raw',
    'part_b_tesla_analysis/data/clean',
    'part_b_tesla_analysis/outputs',
    'report',
]
for f in folders:
    Path(f).mkdir(parents=True, exist_ok=True)
# Git ignores empty folders, so add a placeholder to the ones we commit
for f in ['part_a_vehicle_detection/outputs', 'part_b_tesla_analysis/outputs', 'report']:
    Path(f, '.gitkeep').touch()
```

```gitignore
# S0.4: append to .gitignore
part_a_vehicle_detection/data/
part_a_vehicle_detection/models/
part_b_tesla_analysis/data/raw/
*.zip
*.pt
*.pth
.ipynb_checkpoints/
```

---

## 6. Part A: CNN vehicle detection

All work goes in `part_a_vehicle_detection/notebook.ipynb` (Google Colab, T4 GPU).

### A1: Project setup
*Flowchart subtasks: parent folder, child folders, runtime, libraries, seed.*

**A1.1 Parent folder + clone (Colab)**
```python
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/YOUR-USERNAME/autonomous-driving-capstone.git
%cd autonomous-driving-capstone
```
- **Check:** `!ls` shows `part_a_vehicle_detection`, `part_b_tesla_analysis`, `report`.
- **If it breaks:** *already exists* means you cloned earlier this session, so just `%cd`. If the Drive mount hangs, a pop-up is waiting for you.

**A1.2 Child folders**
```python
import os
base = 'part_a_vehicle_detection'
for sub in ['data', 'models', 'outputs']:
    os.makedirs(f'{base}/{sub}', exist_ok=True)
print(os.listdir(base))
```
If you get `FileNotFoundError`, you're in the wrong folder: `%cd /content/autonomous-driving-capstone`.

**A1.3 Runtime:** *Runtime → Change runtime type → T4 GPU*.
```python
!nvidia-smi
import torch
print('GPU available:', torch.cuda.is_available())
```
If it prints `False`, change the runtime and restart. Free GPUs have usage limits, so A4 saves checkpoints. On a local machine you need an NVIDIA GPU with CUDA PyTorch.

**A1.4 Libraries + seed**
```python
!pip install -q ultralytics opencv-python pyyaml scikit-learn
import random, numpy as np, torch
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
import ultralytics; ultralytics.checks()
```
💾 **Save point:** add a *Decisions log* cell (runtime chosen) → *File → Save a copy in GitHub* → `A1: project setup`.

### A2: Prepare the dataset
*Flowchart subtasks: unzip (start with a subset), inspect images/labels/classes, convert boxes to the model's label format, split train/val/test.*

**A2.1 Unzip**
```python
!cp "/content/drive/MyDrive/Images.zip" /content/Images.zip
!unzip -q /content/Images.zip -d part_a_vehicle_detection/data/
!ls part_a_vehicle_detection/data | head
!df -h /content | tail -1
```
- **Subset rule:** run everything from A2.2 to A4 on about 5% first (`FRACTION = 0.05`), then set it to `1.0` for the final run.
- **If it breaks:** for *No such file*, run `!ls /content/drive/MyDrive` and copy the exact name. For *No space left*, use a fresh session. If the zip has an extra folder level (`Images/Images/…`), note the real path.
- 📌 Also upload **`labels.csv`** (it's outside the zip in our dataset).

**A2.2 Inspect**
```python
from pathlib import Path
from collections import Counter
root = Path('part_a_vehicle_detection/data')
print(Counter(p.suffix.lower() for p in root.rglob('*') if p.is_file()))
```
Open five random images (`PIL.Image.open` / `plt.imshow`) and one label row, then fill in:

| Question | Our answer |
|---|---|
| How many images? | 5,626 |
| What do the labels look like? | one CSV, no header: `id,class,xmin,ymin,xmax,ymax` |
| Do image and label names match one to one? | every image has ≥1 box, but the CSV also has ~104k ids with no image → **filter** |
| Which classes, and how many of each? | 11 classes (see section 2) |
| Any corrupt or label-less images? | check with `Image.open(p).verify()` in try/except |

If class names come in two spellings (`Car`/`car`), lowercase and trim them. Exclude images without labels and labels without images.

**A2.3 Convert boxes to YOLO format**

YOLO reads **one `.txt` per image**, with one line per box: `class x_center y_center width height`, all **normalized to 0–1**.

| What you found in A2.2 | What to do |
|---|---|
| `.txt` with 5 numbers per line | Already YOLO; just check the ranges |
| `.xml` (Pascal VOC) | `voc_to_yolo()` below |
| one `.json` (COCO) | `from ultralytics.data.converter import convert_coco` |
| **`.csv` with xmin, ymin, xmax, ymax** ← *our case* | Group rows by image, same maths |

```python
# Guide's VOC version (for reference)
import xml.etree.ElementTree as ET
def voc_to_yolo(xml_path, class_names):
    root = ET.parse(xml_path).getroot()
    W = int(root.find('size/width').text); H = int(root.find('size/height').text)
    lines = []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip().lower()
        b = obj.find('bndbox')
        xmin, ymin, xmax, ymax = [float(b.find(t).text) for t in ('xmin', 'ymin', 'xmax', 'ymax')]
        cx = (xmin + xmax) / 2 / W; cy = (ymin + ymax) / 2 / H
        w = (xmax - xmin) / W;      h = (ymax - ymin) / H
        lines.append(f'{class_names.index(name)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return '\n'.join(lines)
```

```python
# Our CSV version (same maths; image sizes differ, so read each one)
import pandas as pd
from PIL import Image
IMG_DIR = Path('part_a_vehicle_detection/data/Images')
lab = pd.read_csv('part_a_vehicle_detection/data/labels.csv', header=None,
                  names=['id', 'cls', 'xmin', 'ymin', 'xmax', 'ymax'], dtype={'id': str})
lab['cls'] = lab['cls'].str.strip().str.lower()
have = {p.stem for p in IMG_DIR.glob('*.jpg')}
lab = lab[lab['id'].isin(have)]                      # keep only images we actually have
class_names = sorted(lab['cls'].unique())

def csv_to_yolo(img_id, rows):
    W, H = Image.open(IMG_DIR / f'{img_id}.jpg').size
    out = []
    for r in rows.itertuples():
        cx = (r.xmin + r.xmax) / 2 / W; cy = (r.ymin + r.ymax) / 2 / H
        w = (r.xmax - r.xmin) / W;      h = (r.ymax - r.ymin) / H
        out.append(f'{class_names.index(r.cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')
    return '\n'.join(out)
```
- **Check:** draw the converted boxes on 5 images with `cv2.rectangle` and look at them. Every box must sit on a vehicle. `assert` that all values are between 0 and 1.
- **If it breaks:** shifted or too-big boxes mean x/y were swapped or not divided by the image size. `ValueError: … is not in list` means a class is missing from `class_names`.

**A2.4 Split 70 / 20 / 10**
```
part_a_vehicle_detection/data/
  images/train  images/val  images/test
  labels/train  labels/val  labels/test
  data.yaml
```
```python
import random, shutil
random.seed(42)
FRACTION = 0.05                      # change to 1.0 for the final run
images = sorted(good_image_paths)    # from A2.2, without corrupt files
random.shuffle(images)
images = images[:int(len(images) * FRACTION)]
n = len(images)
splits = {'train': images[:int(.7*n)], 'val': images[int(.7*n):int(.9*n)], 'test': images[int(.9*n):]}
for name, files in splits.items():
    for img in files:
        lbl = label_path_for(img)    # your function: finds the matching label file
        for kind, src in (('images', img), ('labels', lbl)):
            dst = Path(f'part_a_vehicle_detection/data/{kind}/{name}')
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    print(name, len(files))
```
```python
import yaml
cfg = {'path': '/content/autonomous-driving-capstone/part_a_vehicle_detection/data',
       'train': 'images/train', 'val': 'images/val', 'test': 'images/test',
       'names': {i: n for i, n in enumerate(class_names)}}
yaml.safe_dump(cfg, open('part_a_vehicle_detection/data/data.yaml', 'w'))
```
- **Check:** the counts add up to `n`, no file appears in two splits, and every class appears in train.
- **If it breaks:** *No labels found* means `images/train` must mirror `labels/train`. If a rare class is missing from val, increase the fraction.

💾 Log the class list and split sizes in the Decisions log, then commit `A2: dataset prepared`.

### A3: Choose the CNN
*Flowchart subtasks: shortlist YOLO, SSD and Faster R-CNN; compare speed, accuracy and size; pick a pretrained backbone; write down why.*

**A3.1 Shortlist** (copy into a markdown cell)

| Detector | How it works | Strength | Cost for a beginner |
|---|---|---|---|
| **YOLO** | One pass over the image predicts boxes and classes | Fast, easy tooling, good all-round | Lowest: a few lines with `ultralytics` |
| **SSD** | One pass with boxes at several scales | Fast, lighter models | Medium: more setup code |
| **Faster R-CNN** | Proposes regions first, then classifies them | Often strong on small objects | Highest: slower, more code |

**A3.2 Compare on the subset** (about 3 epochs each)
```python
from ultralytics import YOLO
for w in ['yolov8n.pt', 'yolov8s.pt']:
    m = YOLO(w)
    m.train(data='part_a_vehicle_detection/data/data.yaml', epochs=3, imgsz=640, batch=16,
            seed=42, project='part_a_vehicle_detection/outputs', name='trial_' + w[:-3])
```
Optional: add torchvision `fasterrcnn_mobilenet_v3_large_fpn` for the written comparison.
Fill in a table: **model | params (M) | sec/epoch | mAP@0.5 after 3 epochs** (read from each run's `results.csv`).
For `CUDA out of memory`, use batch 8 or 4. For `Dataset not found`, check the `path` in data.yaml.

**A3.3 Pretrained backbone (transfer learning):** start from COCO weights, which already know cars, buses and trucks. Pick the **smallest model that scores close to the larger one** (e.g. `yolov8s.pt`).

**A3.4 Write down why** (4 lines in the Decisions log): what you picked, the comparison numbers, why it suits your data and compute, and what you rejected and why.
💾 `A3: architecture chosen with comparison table`

### A4: Train the model
*Flowchart subtasks: hyperparameters, augmentation, the class and box loss, checkpoints + early stopping, watching the curves.*

**A4.0 Write the target first:** `Target: mAP@0.5 of at least ___ on the test set.` Ask your course contact; otherwise run A4.1 and set a realistic target.

**A4.1 Hyperparameters + smoke test**

| Setting | Start value | Meaning |
|---|---|---|
| `imgsz` | 640 | images resized to 640×640 |
| `batch` | 16 (8/4 if OOM) | images the GPU sees at once |
| `epochs` | 30–50 | full passes over the training images |
| `patience` | 10 | stop early if val doesn't improve for 10 epochs |
| `seed` | 42 | same results every run |
| learning rate | library default | change only if the loss misbehaves |

```python
from ultralytics import YOLO
model = YOLO('yolov8s.pt')           # weights chosen in A3
model.train(data='part_a_vehicle_detection/data/data.yaml', epochs=2, imgsz=640,
            batch=16, seed=42, project='part_a_vehicle_detection/outputs', name='smoke_test')
```
mAP = 0 after 2 epochs on a tiny subset is normal. If it stays at 0 after many epochs, the labels or class numbers are wrong.

**A4.2 Augmentation**
```python
aug = dict(fliplr=0.5, scale=0.5, hsv_v=0.4, mosaic=1.0)
# fliplr: horizontal flip chance | scale: size variation | hsv_v: brightness | mosaic: 4 images stitched into one
```
If results get worse, lower the values. Too much distortion hides small, distant vehicles.

**A4.3 Know your loss:** the library adds a **class loss** (is the vehicle type right?), a **box loss** (is the rectangle in the right place and size?) and a **distribution focal loss** (finer box edges). Find them in `results.csv`: `train/box_loss`, `train/cls_loss`, `val/box_loss`, `val/cls_loss`.

**A4.4 Real training**
```python
# set FRACTION = 1.0 in A2.4 and rebuild the split first
model = YOLO('yolov8s.pt')
model.train(data='part_a_vehicle_detection/data/data.yaml', epochs=40, imgsz=640, batch=16,
            patience=10, seed=42, save_period=5, **aug,
            project='part_a_vehicle_detection/outputs', name='run1')
```
- **Watch:** box and class loss fall, and val mAP50 rises. Check `outputs/run1/results.png`: training loss falling while validation loss rises means **overfitting**.
- **Save the weights twice:** copy `outputs/run1/weights/best.pt` to `part_a_vehicle_detection/models/` **and** to Drive (the Colab disk is wiped).
- **Resume after a disconnect:** `YOLO('part_a_vehicle_detection/outputs/run1/weights/last.pt').train(resume=True)`

| Symptom | Likely cause | Fix |
|---|---|---|
| Training very slow | CPU runtime | switch to GPU (A1.3) |
| Loss is `nan` | LR too high / bad labels | lower LR, check labels are 0..1 |
| mAP stays near 0 | wrong class numbers / label format | redo the A2.3 box-drawing check |
| Colab disconnects | idle / time limit | keep the tab active, resume with `last.pt` |

💾 Commit the notebook and `results.png` (weights are git-ignored): `A4: model trained, run1`

### A5: Evaluate on test data
*Flowchart subtasks: test set; IoU, precision, recall, mAP@0.5; confusion matrix; misses and false detections; **decision: good enough?***

**A5.1**
```python
model = YOLO('part_a_vehicle_detection/models/best.pt')
metrics = model.val(data='part_a_vehicle_detection/data/data.yaml', split='test',
                    project='part_a_vehicle_detection/outputs', name='test_eval')
```
Evaluate only on the **test** split. Scores on training images are always too optimistic.

**A5.2 Metrics**

| Term | Meaning |
|---|---|
| **IoU** | overlap ÷ union of the predicted and true box (1.0 = perfect) |
| **Precision** | of the boxes the model drew, the share that were correct |
| **Recall** | of the real vehicles, the share the model found |
| **mAP@0.5** | average precision over classes, counting a hit when IoU ≥ 0.5 |

```python
print('precision', metrics.box.mp)
print('recall   ', metrics.box.mr)
print('mAP@0.5  ', metrics.box.map50)
print('mAP@0.5:0.95', metrics.box.map)
for i, ap in enumerate(metrics.box.ap50):
    print(metrics.names[i], round(float(ap), 3))
```

**A5.3 Confusion matrix:** `from IPython.display import Image; Image('part_a_vehicle_detection/outputs/test_eval/confusion_matrix.png')`. The diagonal shows correct predictions. Off-diagonal cells show which types get mixed up, and the last row and column show missed vehicles and false detections.

**A5.4 Review errors:** run predictions on about 20 test images and group the problems: small or far vehicles, partly hidden, night or glare, similar-looking classes, labeling mistakes. Write 3 bullets: *"The model misses X most often because Y."*

**A5.5 Decision: good enough?** Compare `metrics.box.map50` with your A4.0 target.
- **Yes:** save the metrics table, then go to A6.
- **No:** back to A4. Change **one thing** at a time: more epochs, a larger model (s→m), a larger `imgsz`, more augmentation, help for rare classes. Name the runs `run2`, `run3`, … and keep a table (*run | change | mAP@0.5*). **Stop after 3–4 attempts** and explain what limited the score. If a new run is worse, undo the last change.

💾 `A5: evaluation and metrics table`

### A6: Run inference and wrap up
**A6.1** Pick 12–20 test images, easy ones plus hard ones (small or far, crowded, night or glare, partly hidden), and copy them to `part_a_vehicle_detection/outputs/samples/`.

**A6.2**
```python
model = YOLO('part_a_vehicle_detection/models/best.pt')
results = model.predict(source='part_a_vehicle_detection/outputs/samples', conf=0.25,
                        save=True, project='part_a_vehicle_detection/outputs', name='inference')
print('saved to', results[0].save_dir)
```
No boxes? Try `conf=0.1`. Too many boxes on one vehicle? Raise to `conf=0.4` or lower `iou` to 0.5.

**A6.3 Check** each image in a grid:

| Image | All vehicles found? | Correct type? | Extra wrong boxes? | Note |
|---|---|---|---|---|
| sample_01 | | | | |

Then state: *"The model found all vehicles in X of N samples and named the type correctly in Y of N."*

**A6.4** Keep `models/best.pt` locally and in Drive (not on GitHub). Add a final markdown cell at the top: goal, data and classes, model and why, results table (P, R, mAP@0.5), three findings, honest limits (small dataset, rare classes, daytime bias). Then *Restart → Run all*.
💾 `A6: inference results and Part A summary`. **Part A is done.**

---

## 7. Part B: Tesla deaths analysis

All work goes in `part_b_tesla_analysis/notebook.ipynb`. Put the CSV in `data/raw/` and **never edit it**. Save clean data to `data/clean/`.

### B1: Frame the problem
**B1.1** First markdown cell: *"Goal: analyze the usage of autopilot and its effect on road safety, using the Tesla deaths dataset."*

**B1.2 / B1.3 Question → phase → output plan** (your checklist for all of Part B):

| Question from the problem statement | Answered in | Output |
|---|---|---|
| Number of events by date | B4 | Line chart |
| Events per year, for each state and country | B4 | Bar chart + table |
| Events per day, for each state and country | B4 | Bar chart |
| Number of deaths in each accident | B5 | Histogram + count table |
| How many times did the Tesla driver die | B5 | Single number with context |
| Proportion of events with ≥1 occupant death | B5 | Percentage with counts |
| Distribution of events hitting a cyclist/pedestrian | B6 | Bar chart |
| Occupant/driver death together with a cyclist/pedestrian | B6 | Count |
| Frequency of colliding with other vehicles | B6 | Bar chart |
| Distribution of events across models | B7 | Bar chart |
| Distribution of verified autopilot deaths | B7 | Bar chart or histogram |

**B1.4**
```python
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', None)
```

### B2: Inspect the data
```python
df = pd.read_csv('part_b_tesla_analysis/data/raw/Tesla - Deaths.csv', encoding='latin-1')  # our real file name + encoding
df.head()
print(df.shape)
df.columns = df.columns.str.strip()          # removes stray spaces in names
print(list(df.columns))
df.info()

missing = df.isna().sum().to_frame('missing')
missing['percent'] = (missing['missing'] / len(df) * 100).round(1)
missing.sort_values('missing', ascending=False)

print('exact duplicate rows:', df.duplicated().sum())
print('repeated case numbers:', df['Case #'].duplicated().sum())
```
**Check:** fill in a "before" data-quality table (rows, columns, columns with missing data, duplicates).
`KeyError: 'Deaths'` means the name differs, so copy it from the printed list.

### B3: Clean and prepare
**B3.1 Drop unused columns.** Keep a column only if a B1 question needs it. Keep `Description` until the end, to check odd rows.
```python
drop_cols = [c for c in df.columns if c.startswith('Deceased') or c == 'Source']
df = df.drop(columns=drop_cols)
df = df.loc[:, ~df.columns.str.startswith('Unnamed')]   # our 2 empty columns
```
**B3.2 Fix dates and numbers**
```python
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
print('unparsed dates:', df['Date'].isna().sum())
print('year mismatch:', (df['Date'].dt.year != df['Year']).sum())
for c in ['Deaths', 'Other vehicle']:          # replace with the count columns in your file
    df[c] = pd.to_numeric(df[c], errors='coerce')
```
If many dates fail to parse, try `dayfirst=True` or look at `df['Date'].head(20)`.

**B3.3 Missing values and duplicates: never fill blindly.** For each gappy column, run `df[col].value_counts(dropna=False)` and read the column description. A blank in a count or flag column *may* mean "none", but check against `Description` on a few rows before filling with 0. Remove only exact duplicates, or repeated case numbers you've confirmed are the same event. Log one line per column, then rerun B2.3 and B2.4 and compare with the "before" picture.

**B3.4 Helper columns + save**
```python
df['year'] = df['Date'].dt.year
df['month'] = df['Date'].dt.month
df['weekday'] = df['Date'].dt.day_name()
# define the occupant-death flag only after reading how the driver/occupant columns are coded:
# print(df['Tesla driver'].value_counts(dropna=False))
df.to_csv('part_b_tesla_analysis/data/clean/tesla_deaths_clean.csv', index=False)
```
💾 `B1-B3: framed, inspected and cleaned the data`

### B4: Events over time and place
Start each section by reloading the clean file: `df = pd.read_csv('part_b_tesla_analysis/data/clean/tesla_deaths_clean.csv', parse_dates=['Date'])`.
**Chart habits:** a title that says what's shown, labelled axes, numbers on the bars, `plt.savefig('part_b_tesla_analysis/outputs/<name>.png', dpi=150, bbox_inches='tight')`.

```python
# B4.1 by date (shown per month: single days are mostly 0 or 1)
by_date = df.groupby('Date').size()
by_month = by_date.resample('M').sum()          # use 'ME' on newer pandas
by_month.plot(figsize=(11, 4), title='Events per month')
plt.ylabel('Events'); plt.savefig('part_b_tesla_analysis/outputs/events_per_month.png', dpi=150, bbox_inches='tight')
print(by_date.describe())

# B4.2 per year
per_year = df['year'].value_counts().sort_index()
ax = per_year.plot(kind='bar', figsize=(9, 4), title='Events per year')
ax.bar_label(ax.containers[0]); plt.ylabel('Events')

# B4.3 per day of the week
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
per_day = df['weekday'].value_counts().reindex(order)
ax = per_day.plot(kind='bar', figsize=(8, 4), title='Events by day of the week')
ax.bar_label(ax.containers[0])

# B4.4 by state and country
print(df['Country'].value_counts())
top_states = df.groupby(['Country', 'State']).size().sort_values(ascending=False).head(10)
print(top_states)
year_country = pd.crosstab(df['year'], df['Country'])
year_country.plot(kind='bar', stacked=True, figsize=(10, 4), title='Events per year by country')
```
- **Checks:** the `by_date` total equals `len(df)`. Note whether later years look different only because the dataset covers part of a year. The guide reads "per day" as **day of week** (B4.3) **and** by date (B4.1).
- Standardize state spellings (`CA`, `Ca`, `California`) with `df['State'].str.strip().str.upper()`. Keep missing states for non-US countries as `Unknown`.

💾 `B4: events over time and place`

### B5: Death patterns
```python
# B5.1 deaths per accident
print(df['Deaths'].value_counts().sort_index())
print('total deaths:', df['Deaths'].sum(), ' events:', len(df), ' mean per event:', round(df['Deaths'].mean(), 2))
sns.countplot(data=df, x='Deaths'); plt.title('Deaths per accident')

# B5.2 Tesla driver deaths: read the coding first, don't guess
print(df['Tesla driver'].value_counts(dropna=False))
driver_died = df['Tesla driver'].notna() & (df['Tesla driver'] != 0)   # adjust to the real coding
print('events with a driver death:', driver_died.sum())

# B5.3 share of events with ≥1 occupant death
df['occupant_death'] = driver_died | (df['Tesla occupant'].notna() & (df['Tesla occupant'] != 0))
share = df['occupant_death'].mean() * 100
print(f"{df['occupant_death'].sum()} of {len(df)} events = {share:.1f}%")

# B5.4 deaths by year
deaths_year = df.groupby('year')['Deaths'].sum()
ax = deaths_year.plot(kind='bar', figsize=(9, 4), title='Deaths per year'); ax.bar_label(ax.containers[0])
```
Write the "driver died" rule in a markdown cell and spot-check 5 `Description` rows. Always report **count and percent** together. Describe patterns without claiming causes.
💾 `B5: death patterns`

### B6: Collision patterns
```python
# B6.1 cyclists/pedestrians
cp_col = 'Cyclists/ Peds'                      # use the exact printed name
print(df[cp_col].value_counts(dropna=False))
df['cyc_ped'] = pd.to_numeric(df[cp_col], errors='coerce').fillna(0)
df['cyc_ped'].value_counts().sort_index().plot(kind='bar', title='Cyclists or pedestrians hit per event')
print('events with ≥1 cyclist/ped:', (df['cyc_ped'] > 0).sum())

# B6.2 occupant/driver death together with a cyclist/pedestrian
both = df['occupant_death'] & (df['cyc_ped'] > 0)
print('events with both:', both.sum())
print(pd.crosstab(df['occupant_death'], df['cyc_ped'] > 0, margins=True))

# B6.3 other vehicles
ov = pd.to_numeric(df['Other vehicle'], errors='coerce').fillna(0)
print('events with another vehicle:', (ov > 0).sum(), 'of', len(df))
ov.value_counts().sort_index().plot(kind='bar', title='Other vehicles involved per event')
```
**B6.4:** give each chart a title, axis labels and `ax.bar_label`, and save it as a PNG. Floats like `1.0` mean you should use `.astype(int)` after filling. For crowded labels, use a bigger `figsize` or `plt.xticks(rotation=45)`.
💾 `B6: collision patterns`

### B7: Models and autopilot
```python
# B7.1 events by model (merge variants like 'Model 3', 'model 3', 'Model3' first)
df['Model'] = df['Model'].astype('string').str.strip()
model_counts = df['Model'].value_counts(dropna=False)
ax = model_counts.plot(kind='bar', figsize=(9, 4), title='Events by Tesla model'); ax.bar_label(ax.containers[0])

# B7.2 verified autopilot deaths
vcol = 'Verified Tesla Autopilot Deaths'
print(df[vcol].value_counts(dropna=False))
df[vcol].value_counts(dropna=False).sort_index().plot(kind='bar', title='Verified autopilot deaths per event')

# B7.3 autopilot-claimed vs the rest
ac = 'Autopilot claimed'
print(df[ac].value_counts(dropna=False))
print(pd.crosstab(df[ac].fillna('Not stated'), df['Model'].fillna('Unknown'), margins=True))
print(df.groupby(df[ac].notna())['Deaths'].agg(['count', 'sum', 'mean']))

# B7.4 flag missing values
flag = df['Model'].isna() | df[ac].isna()
print(flag.sum(), 'rows have a missing model or autopilot value')
```
The claim column records a **claim, not proof**. Report missing rows openly in the limits; don't drop them silently.
💾 `B7: models and autopilot`

### B8: Insights and report
- **B8.1** Extend the B1 table with **Answer (with numbers)** and **Chart file**, e.g. `Events per year | … | events_per_year.png`. A blank row means a question isn't finished.
- **B8.2 Limits (3–5 lines):** the data counts reported incidents only. There is no distance driven or number of cars on the road, so counts can't be turned into a risk rate. Some model and autopilot values are missing. "Autopilot claimed" records a claim.
- **B8.3 Careful conclusion:** use "in this dataset" and "the data shows". Don't claim autopilot causes or prevents deaths. Say what extra data (exposure) would be needed.
- **B8.4** Add a summary cell at the top (goal, data, three findings, limits), then *Restart → Run all*. Reload the clean CSV at the start of each section.

💾 `B8: insights, limits and Part B summary`. **Part B is done.**

---

## 8. Finish

**F1:** *Restart → Run all* both notebooks. Fix only the first failing cell, then run again.

**F2 README template**
```markdown
# Autonomous Driving Capstone
A CNN vehicle detector (Part A) and a road-safety analysis of Tesla autopilot incidents (Part B).
![Sample detections](part_a_vehicle_detection/outputs/inference/sample_01.jpg)

## Part A: Vehicle detection
- Task: predict the vehicle type in an image and draw a box around it
- Model: ___ (pretrained, fine-tuned), trained on ___ images
- Results on the test set: precision ___, recall ___, mAP@0.5 ___
- What the model gets wrong: ___

## Part B: Tesla deaths analysis
- Question: how is autopilot used and what does it show about road safety?
- Key findings: (1) ___ (2) ___ (3) ___
- Limits: ___

## Project structure
part_a_vehicle_detection, part_b_tesla_analysis, report
## How to run
Open each notebook in Google Colab, install requirements.txt, place the datasets as described in the notebook.
## Data
Datasets come from the course and are not included. See the notebook for how to obtain them.
```

**F3: 7-slide deck → `report/capstone_summary.pdf`**
1. Problem and goal (both parts) · 2. Part A approach and model choice · 3. Part A results (metrics + sample detections) · 4. Part B data and cleaning · 5. Part B key findings (2–3 charts) · 6. Limits and next steps · 7. Takeaway.
*Every number must match the notebook, with one idea per slide.*

**F4: Push:** `git add .` → `git commit -m "Add README, report and final results"` → `git push`. On github.com, check that the notebooks show outputs, the README renders and the PDF opens, and that there are **no zip, weights or raw data** files. *Unable to render* means you should clear heavy outputs. Add topics `computer-vision`, `object-detection`, `data-analysis`, `pandas` and pin the repo. ⚠️ Check that the course allows publishing, and don't upload the dataset or problem deck.

**F5 Resume lines**
- *Built a CNN-based vehicle detector with transfer learning (mAP@0.5 of ___ on a held-out test set) that predicts vehicle type and localizes it with bounding boxes.*
- *Analyzed ___ Tesla incident records in pandas (cleaning, EDA, visual reporting) to study autopilot use and road safety; published the work with a README and summary deck on GitHub.*

---

## 9. Troubleshooting

| Symptom | Most likely cause | Fix | Step |
|---|---|---|---|
| `FileNotFoundError` | wrong path or file name | `!ls <folder>`, copy the exact name | any |
| `ModuleNotFoundError` | library not installed | `!pip install <name>`, restart | A1.4, B1.4 |
| GPU shows `False` | CPU runtime | change runtime type → GPU, restart | A1.3 |
| `CUDA out of memory` | batch / image too big | `batch=8` or `4`, `imgsz=512` | A3.2, A4.1 |
| `No labels found` | image & label folders don't mirror | `images/train` ↔ `labels/train` | A2.4 |
| mAP stays near 0 | wrong class numbers / label format | draw converted boxes and look | A2.3, A4.1 |
| Loss is `nan` | LR too high / labels outside 0–1 | lower LR, assert ranges | A4.4 |
| Colab disconnected | idle / usage limit | resume from `last.pt` | A4.4 |
| No boxes at inference | confidence too high | `conf=0.1` and test | A6.2 |
| `KeyError` on a column | spelling / stray space | print `df.columns`, copy the real name | B2.2 |
| Dates don't parse | unusual format | print 20 values, `dayfirst=True` | B3.2 |
| Counts don't add up | NaNs dropped by a filter | `dropna=False` in `value_counts` | B4–B7 |
| `git push` rejected | remote has newer changes | `git pull --rebase`, then push | S0.6 |
| Push refused: large file | zip/weights committed | `git rm --cached <file>`, `.gitignore` | F4 |

> If a step has failed three times, write down the exact error and what you tried, then ask for help with that note.

---

## 10. Final checklist
- [ ] Stage 0: repository, folder tree, `.gitignore`, `requirements.txt` pushed
- [ ] A1: parent and child folders, GPU runtime, libraries, seed
- [ ] A2: data unzipped, inspected, boxes converted, split saved with `data.yaml`
- [ ] A3: YOLO, SSD and Faster R-CNN compared, backbone chosen, reason written
- [ ] A4: target written first, hyperparameters, augmentation, trained with checkpoints
- [ ] A5: IoU, precision, recall, mAP@0.5, confusion matrix, error review, good-enough decision logged
- [ ] A6: sample inference images saved, model saved, Part A summary written
- [ ] B1–B3: goal, question table, data inspected, clean file saved
- [ ] B4–B7: every question in the B1 table answered with a number and a chart
- [ ] B8: findings, limits and careful conclusion written
- [ ] Finish: README, PDF deck, GitHub check, resume lines
